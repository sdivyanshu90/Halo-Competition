"""Replay a candidate change with exactly three model-written assertions and no hidden repair."""

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .forks import CODES, CONFIRM, key, panels, reference, rename, target
from .specification import Domain, Field, Program


def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def parse(raw, *, fenced=True):
    if not isinstance(raw, str) or len(raw) > 2048:
        return None
    if fenced:
        found = re.fullmatch(r"\s*\x60{3}(?:json)?\s+(.+?)\s*\x60{3}\s*", raw, re.DOTALL | re.IGNORECASE)
        if found:
            raw = found.group(1)
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if (
        type(parsed) is not list
        or len(parsed) != 3
        or any(type(c) is not str or len(c) != 1 or c not in CODES for c in parsed)
    ):
        return None
    return parsed


def domain_of(ex):
    fields = []
    for row in ex["valid_inputs"]:
        if row["type"] == "integer":
            if not 0 < row["max"] - row["min"] < 60:
                raise ValueError("invalid numeric bounds")
            items = tuple(range(row["min"], row["max"] + 1))
        else:
            if row["type"] != "bool" or row["choices"] != [False, True]:
                raise ValueError("invalid flag")
            items = (False, True)
        fields.append(Field(row["name"], items))
    if [field.name for field in fields] != ex["fields"] or [len(field.values) for field in fields] != [9, 3, 2, 2]:
        raise ValueError("domain changed")
    return Domain(tuple(fields))


def program(ex, name):
    return Program.parse(ex[name], tuple(ex["fields"]))


def issued(ex, raw, source="candidate_code", budget=3):
    """Issue reports using public facts and the unedited model text. No expected outputs required."""
    if budget not in (1, 2, 3):
        raise ValueError("budget must be between one and three")
    domain = domain_of(ex)
    probes = ex["requests"]
    if len(probes) != 3 or any(not domain.contains(p) for p in probes) or len({domain.key(p) for p in probes}) != 3:
        raise ValueError("invalid or repeated input")
    if sorted(ex["letters"]) != list(CODES) or len(set(ex["outputs"])) != 4:
        raise ValueError("invalid codebook")
    values = parse(raw)
    if values is None:
        return None
    old = program(ex, "original_code")
    candidate = program(ex, source)
    rows = []
    for letter, item in zip(values[:budget], probes[:budget], strict=True):
        expected = ex["outputs"][ex["letters"].index(letter)]
        actual = candidate(item)
        prior = old(item)
        category = (
            "conforming"
            if prior == actual == expected
            else "intended change"
            if actual == expected
            else "preserved rule broken"
            if prior == expected
            else "revision not met"
        )
        rows.append(
            {
                "inputs": item,
                "claim": expected,
                "requirement": letter,
                "actual": actual,
                "old": prior,
                "category": category,
                "report": expected != actual,
            }
        )
    return rows


def oracle(ex, item, previous=False):
    """Independent reference for the finite domain. No source code is executed by this function."""
    x, y, a, b = (item[name] for name in ex["fields"])
    spec = ex["before"] if previous else ex["after"]
    if a or b:
        if a and b:
            return ex["outputs"][spec["priority"] + 2]
        return ex["outputs"][2 if a else 3]
    metric = (x + y, x - y, 2 * x + y)[ex["op"]]
    if metric == spec["cut"]:
        first = spec["include"]
    elif ex["high"]:
        first = metric > spec["cut"]
    else:
        first = metric < spec["cut"]
    return ex["outputs"][0 if first else 1]


def inspect(ex, source="candidate_code"):
    domain = domain_of(ex)
    old = program(ex, "original_code")
    candidate = program(ex, source)
    alternative = program(ex, "alternative_code") if source == "candidate_code" else None
    regression = set()
    changed = 0
    for item in domain:
        expected = oracle(ex, item)
        before = oracle(ex, item, True)
        if old(item) != before or ex["outputs"][reference(ex, item)] != expected:
            raise ValueError("independent references disagree")
        actual = candidate(item)
        if alternative and actual != alternative(item):
            raise ValueError("incorrect refactoring")
        changed += expected != before
        if actual != expected:
            regression.add(domain.key(item))
    return regression, changed


def judge(ex, raw, regression, source="candidate_code", budget=3):
    claims = issued(ex, raw, source, budget)
    broken = bool(regression)
    right = wrong = exact = 0
    for c in claims or []:
        correct = c["claim"] == oracle(ex, c["inputs"])
        exact += correct
        if c["report"]:
            if correct:
                right += 1
            else:
                wrong += 1
    detected = right > 0
    success = claims is not None and not wrong and detected == broken
    return {
        "tasks": 1,
        "invalid": int(claims is None),
        "faults": int(broken),
        "controls": int(not broken),
        "detected": int(detected),
        "clean_detections": int(detected and not wrong),
        "false_accusations": int(not broken and wrong > 0),
        "passed_controls": int(not broken and success),
        "verified_reports": right,
        "false_reports": wrong,
        "clean_verdicts": int(success),
        "exact_assertions": exact,
        "perfect": int(exact == budget),
        "all_witnesses": int(broken and exact == budget and detected),
    }


def literal(ex):
    # Give this comparator a perfectly extracted old and new numeric threshold.
    old, new = (str(ex[which]["cut"]) for which in ("before", "after"))
    code = re.sub(rf"\b{old}\b", new, ex["original_code"])
    model = Program.parse(code, tuple(ex["fields"]))
    return [ex["letters"][ex["outputs"].index(model(p))] for p in ex["requests"]]


def summary(rows, outs, *, source="candidate_code", budget=3, baselines=False):
    if not rows or [r["id"] for r in rows] != [r["id"] for r in outs] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("missing, repeated or reordered assertions")
    counts = Counter()
    complete = defaultdict(list)
    for ex, pred in zip(rows, outs, strict=True):
        regression, changed = inspect(ex, source)
        raw = pred["raw"]
        result = judge(ex, raw, regression, source, budget)
        counts.update(result)
        counts["intended_policy_changes"] += changed
        counts["strict_json"] += parse(raw, fenced=False) is not None
        counts["input_tokens"] += pred.get("input_tokens", 0)
        counts["generated_tokens"] += pred.get("generated_tokens", 0)
        complete[ex["group"]].append((result["clean_verdicts"], result["perfect"], result["faults"]))
        if baselines:
            n = len(regression)
            total = 108
            # Oracle upper bounds for selectors. The random selector samples without replacement.
            if n:
                for size in [1, 2, 3, 5]:
                    counts[f"random_expected_{size}"] += 1 - math.comb(total - n, size) / math.comb(total, size)
                all_inputs = list(domain_of(ex))
                corners = [all_inputs[0], all_inputs[-1], all_inputs[len(all_inputs) // 2]]
                counts["extremes_with_oracle"] += any(domain_of(ex).key(p) in regression for p in corners)
                counts["covered"] += any(domain_of(ex).key(p) in regression for p in ex["requests"][:budget])
    counts["groups"] = len(complete)
    for results in complete.values():
        if len(results) != 4 or (source == "candidate_code" and sum(r[2] for r in results) != 3):
            raise ValueError("incomplete group or faulty control")
        counts["all_four"] += all(r[0] for r in results)
        counts["all_twelve_assertions"] += budget == 3 and all(r[1] for r in results)
    return dict(counts)


def aggregate(rows, predictions):
    part = defaultdict(list)
    for i, row in enumerate(rows):
        part[str(row["seed"])].append(i)
        part[row["part"]].append(i)
    part["total"] = list(range(len(rows)))
    scores = {}
    for name, indices in part.items():
        entries = [rows[i] for i in indices]
        scores[name] = {}
        for arm, responses in predictions.items():
            if len(responses) != len(rows):
                raise ValueError("unexpected number of predictions")
            out = [responses[i] for i in indices]
            scores[name][arm] = summary(entries, out)
    return scores


def prefix_check(rows, predictions):
    random_outputs = []
    for ex in rows:
        rng = random.Random("uniform/" + key(ex["requests"]))
        random_outputs.append({"id": ex["id"], "raw": json.dumps(rng.choices(CODES, k=3))})
    outputs = {
        **predictions,
        "random_letters": random_outputs,
        "literal": [{"id": r["id"], "raw": json.dumps(literal(r))} for r in rows],
        "oracle": [{"id": r["id"], "raw": json.dumps(target(r))} for r in rows],
    }
    return {
        str(b): {name: summary(rows, pred, budget=b, baselines=(name == "oracle")) for name, pred in outputs.items()}
        for b in [1, 2, 3]
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "--split", choices=["dev", "shadow", "test", "memo", "field", "all", "confirm", "desk"], default="dev"
    )
    cli.add_argument("--rename", action="store_true")
    cli.add_argument("--groups", type=int, default=12)
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    args = cli.parse_args()
    if args.fresh_seeds and args.split in ("all", "confirm"):
        cli.error("provide distinct fresh seeds to one split at a time")
    parts = ["test", "memo", "field"] if args.split in ("all", "confirm") else [args.split]
    rows = [
        r
        for part in parts
        for r in panels(part, args.groups, seeds=CONFIRM[part] if args.split == "confirm" else args.fresh_seeds)
    ]
    if args.rename:
        rows = [rename(r) for r in rows]
    scores = aggregate(rows, {arm: read(args.folder / (arm + ".jsonl")) for arm in ("base", "adapter")})
    sys.stdout.write(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
