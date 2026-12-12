"""Recompute every decision from saved logits or generated text. No model libraries required."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .leases import ACTIONS, INSTRUCTION, action, audit, cases, examples_for


def parse(text, *, relaxed=False):
    if relaxed:
        match = re.fullmatch(r"\s*\x60{3}(?:json)?\s+(.+?)\s*\x60{3}\s*", text, re.IGNORECASE | re.DOTALL)
        if match:
            text = match.group(1)
    try:
        pairs = json.loads(text, object_pairs_hook=list)
    except ValueError:
        return None
    for act in ACTIONS:
        if pairs == [("action", act)]:
            return act
    return None


def verified(record, variant):
    if variant in ("free", "relaxed"):
        if parse(record["raw"]) != record["prediction"]:
            raise ValueError("stored JSON label differs from generated text")
        return parse(record["raw"], relaxed=variant == "relaxed")
    logits = record["logits"]
    if len(logits) != 3 or not all(math.isfinite(x) for x in logits):
        raise ValueError("invalid action scores")
    winner = ACTIONS[max(range(3), key=logits.__getitem__)]
    if record["prediction"] != winner:
        raise ValueError("choice is inconsistent with the logits")
    return winner


def check_panels(rows):
    panels = defaultdict(set)
    for row in rows:
        state = row["state"]
        sign = (state["age"] > state["ttl"]) - (state["age"] < state["ttl"])
        panels[row["group"]].add((state["lookup"], state["protected"], sign))
        if action(state) != row["action"]:
            raise ValueError("labels disagree with the contract")
    if not panels or any(len(group) != 12 for group in panels.values()) or len(rows) != 12 * len(panels):
        raise ValueError("missing or duplicated state")


def variants(rows, folder):
    for arm in ("base", "adapter"):
        for method in ("choice", "no-clock", "free", "relaxed"):
            kind = "free" if method == "relaxed" else method
            pred = read(folder / f"{arm}-{kind}.jsonl")
            if [r["id"] for r in rows] != [p["id"] for p in pred]:
                raise ValueError("prediction id mismatch")
            yield arm + "-" + method, [{"id": p["id"], "prediction": verified(p, method)} for p in pred]
    for arm in ("always_lookup", "always_escalate", "clock_only", "conservative", "interpreter"):
        pred = []
        for row in rows:
            state = row["state"]
            rule = {
                "always_lookup": "lookup",
                "always_escalate": "escalate",
                "clock_only": "retry" if state["age"] < state["ttl"] else "escalate",
                "conservative": "lookup" if state["lookup"] else "escalate",
                "interpreter": action(state),
            }
            pred.append({"id": row["id"], "prediction": rule[arm]})
        yield arm, pred


def delay_test(rows, predictions, minutes):
    """Simulate a queue. We count duplicate exposure, never actual purchases or charges."""
    if minutes < 0:
        raise ValueError("queue duration must be nonnegative")
    stats = Counter(retries=0, expired_during_queue=0, invalid_at_dispatch=0, invalid_after_clock_check=0)
    for row, record in zip(rows, predictions, strict=True):
        if record["id"] != row["id"]:
            raise ValueError("wrong record")
        if record["prediction"] != "retry":
            continue
        s = row["state"]
        age = s["age"]
        live = age + minutes < s["ttl"]
        stats["retries"] += 1
        stats["expired_during_queue"] += age < s["ttl"] and not live
        stats["invalid_at_dispatch"] += not live or not s["protected"]
        stats["invalid_after_clock_check"] += live and not s["protected"]
    return dict(stats)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalized(row):
    return re.sub(r"\d+", "#", row["prompt"].removesuffix(INSTRUCTION))


def report(folder, split, count, *, examples=False, fresh_seeds=None):
    rows = list(cases(split, count, fresh_seeds=fresh_seeds))
    check_panels(rows)
    training = list(cases("train", 192, contrast=True, expanded=True))
    training_forms = {normalized(row) for row in training}
    testing_forms = {normalized(row) for row in rows}
    if training_forms & testing_forms:
        raise ValueError("training overlap after masking numbers")
    if examples:
        rows = examples_for(rows)
    results = {}
    delays = {}
    for method, pred in variants(rows, folder):
        metrics = audit(rows, pred)
        metrics["invalid"] = sum(p["prediction"] not in ACTIONS for p in pred)
        results[method] = metrics
        if method in ("base-choice", "adapter-choice"):
            delays[method] = {str(m): delay_test(rows, pred, m) for m in (0, 1, 5)}
    groups = sorted({r["group"] for r in rows})
    seeds = sorted({g.split("/")[0] for g in groups})
    per_seed = {}
    for seed in seeds:
        subset = [r for r in rows if r["group"].split("/")[0] == seed]
        per_seed[seed] = {}
        for method in ("base-choice", "adapter-choice"):
            values = read(folder / (method + ".jsonl"))
            per_seed[seed][method] = audit(subset, [v for v in values if v["id"].split("/")[0] == seed])
    return {
        "total": results,
        "seeds": per_seed,
        "delay": delays,
        "unique_training_forms": len(training_forms),
        "unique_test_forms": len(testing_forms),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--split", default="test", choices=["dev", "field", "test", "challenge", "tickets"])
    cli.add_argument("--groups", type=int, default=16)
    cli.add_argument("--examples", action="store_true")
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    args = cli.parse_args()
    scores = report(args.folder, args.split, args.groups, examples=args.examples, fresh_seeds=args.fresh_seeds)
    sys.stdout.write(json.dumps(scores, indent=2) + "\n")
