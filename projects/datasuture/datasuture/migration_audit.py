"""Diagnose the behavior of generated SQL on more ledgers, without using it to edit the answer."""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from .migration_check import clarification_first, execute, fixtures, parse, probes, reference, report
from .migrations import DIMENSIONS, SPLITS, evaluation


def additional(group, count=12):
    """Stress sparse feeds, cancellation and repeated adjustment histories."""
    gen = random.Random("additional/" + group)
    for _ in range(count):
        sources = []
        events = []
        for rid in gen.sample(range(90_000, 500_000), gen.randint(3, 16)):
            sources.append((rid, gen.randrange(5), gen.randint(-8000, 8000), gen.choice([1, 2, 8, 13])))
            for key in gen.sample(range(11, 52), gen.randint(0, 5)):
                for ver in gen.sample(range(1, 50), gen.randint(1, 6)):
                    amount = gen.choice([None, 0, gen.randint(-500, 500), gen.randint(1, 500)])
                    events.append((rid, key, ver, amount, gen.randrange(2)))
        gen.shuffle(sources)
        gen.shuffle(events)
        yield sources, events


def signature(dbs, state):
    return tuple(tuple(reference(db, state)) for db in dbs)


def signatures(dbs):
    lookup = {signature(dbs, state): state for state in product((False, True), repeat=len(DIMENSIONS))}
    if len(lookup) != 2 ** len(DIMENSIONS):
        raise ValueError("indistinguishable contracts")
    return lookup


def behavior(rows, predictions):
    checked = report(rows, predictions)
    counts = Counter()
    counts["public_contract_signatures"] = len(signatures(list(probes())))
    wrong = Counter()
    confusions = defaultdict(Counter)
    groups = defaultdict(list)
    for row, pred, out in zip(rows, predictions, checked["details"], strict=True):
        groups[row["group"]].append((row, pred, out))
    for gid, items in groups.items():
        dbs = list(fixtures(gid))
        all_states = signatures(dbs)
        counts["distinct_contracts_per_group"] = len(all_states)
        counts["groups"] += 1
        extra = list(additional(gid))
        for row, pred, out in items:
            label = out["expected"]
            confusions[label][out["predicted"]] += 1
            if out["predicted"] == "repair" and label != "repair":
                counts["unwanted_repairs"] += 1
            parsed = parse(pred["raw"], propose=row.get("propose", False))
            if label == "no_change" and row.get("propose", False) and parsed and "sql" in parsed:
                counts["unchanged_same_text"] += parsed["sql"].strip() == row["deployed"].strip()
                counts["unchanged_correct_new_text"] += (
                    out["exact"] and parsed["sql"].strip() != row["deployed"].strip()
                )
            if label != "repair" or not parsed or "sql" not in parsed:
                continue
            query = parsed["sql"]
            seen = [execute(row["columns"], query, db) for db in dbs]
            counts["repair_queries"] += 1
            counts["empty_database"] += seen[0] == []
            counts["no_feed"] += seen[1] == reference(dbs[1], row["after"])
            counts["one_nontrivial_database"] += seen[2] == reference(dbs[2], row["after"])
            if None in seen:
                counts["failed_execution_or_schema"] += 1
                continue
            counts["executable"] += 1
            matching = all_states.get(tuple(tuple(r) for r in seen))
            if matching is None:
                counts["other_semantics"] += 1
                continue
            mismatch = [d for d, a, b in zip(DIMENSIONS, matching, row["after"], strict=True) if a != b]
            if mismatch:
                counts["different_contract"] += 1
                wrong.update(mismatch)
                continue
            if not out["exact"]:
                counts["matching_behavior_wrong_action"] += 1
                continue
            counts["six_correct"] += 1
            ok = [execute(row["columns"], query, d) == reference(d, row["after"]) for d in extra]
            counts["extra_databases_tested"] += len(ok)
            counts["extra_databases_correct"] += sum(ok)
            counts["all_eighteen_correct"] += all(ok)
    return {"confusions": confusions, "behavior": counts, "different_contract_fields": wrong}


def paired(rows, base, adapter):
    grouped = defaultdict(list)
    comparisons = Counter()
    for case, left, right in zip(rows, base, adapter, strict=True):
        if not case["id"] == left["id"] == right["id"]:
            raise ValueError("unpaired task")
        a, b = left["exact"], right["exact"]
        comparisons[("both" if b else "base_only") if a else ("adapter_only" if b else "neither")] += 1
        grouped[case["group"]].append(int(b) - int(a))
    by_seed = defaultdict(list)
    for name, changes in grouped.items():
        if len(changes) != 6:
            raise ValueError("incomplete group")
        by_seed[name.split("/")[0]].append(sum(changes))
    rng = random.Random(31729)
    samples = sorted(
        100 * sum(sum(rng.choices(v, k=len(v))) for v in by_seed.values()) / len(rows) for _ in range(5000)
    )
    return {
        "paired": comparisons,
        "bootstrap_95_pp": [samples[125], samples[4874]],
        "resamples": 5000,
        "unit": "six cases resampled together within each case seed",
    }


def guarded(directory, zero_shot, rows):
    """Secondary policy. Honor a zero-shot clarification before consulting the three-shot answer."""
    results = {}
    for arm in ("base", "adapter"):
        filename = arm + ".jsonl"
        few = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
        zero = [json.loads(line) for line in (zero_shot / filename).read_text().splitlines()]
        if not all(r.get("propose") for r in rows):
            raise ValueError("the clarification policy requires proposals")
        replies = clarification_first(zero, few)
        results[arm] = {
            "early_clarifications": sum(first is r for first, r in zip(zero, replies, strict=True)),
            "scores": report(rows, replies)["scores"],
            "outcomes": behavior(rows, replies)["confusions"],
        }
    return results


def audit(directory, rows):
    results = {}
    arms = []
    for arm in ("base", "adapter"):
        data = [json.loads(line) for line in (directory / (arm + ".jsonl")).read_text().splitlines()]
        side = report(rows, data)
        arms.append(side["details"])
        results[arm] = {**behavior(rows, data), "scores": side["scores"]}
    results["comparison"] = paired(rows, *arms)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("--groups", type=int, default=4)
    cli.add_argument("--split", choices=SPLITS, default="all")
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    cli.add_argument("--guard-with", type=Path, help="Zero-shot output directory for the secondary policy")
    cli.add_argument("--mixed", action="store_true")
    cli.add_argument("--propose", action="store_true")
    cli.add_argument("--blind", action="store_true", help="Keep the deployed SQL out of all model messages")
    args = cli.parse_args()
    examples = evaluation(
        args.split, args.groups, seeds=args.fresh_seeds, mixed=args.mixed, propose=args.propose, blind=args.blind
    )
    result = audit(args.directory, examples)
    if args.guard_with:
        result["guard"] = guarded(args.directory, args.guard_with, examples)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
