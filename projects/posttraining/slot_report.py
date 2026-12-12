"""Check full sheet repairs and control calculations from frozen field answers on CPU."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from slots import SEEDS, STRICT_SEEDS, apply, disjoint, prior_states, reference, split, states


def controls(rows):
    direct, invalidate, minimal, noop = [], [], [], []
    for row in rows:
        old, new, cap, floor, reserve, fork = row["operands"]
        before = reference(old, cap, floor, reserve, fork)
        after = reference(new, cap, floor, reserve, fork)
        i = row["index"]
        if (before[i], after[i]) != (row["before"], row["after"]):
            raise ValueError("incorrect arithmetic state")
        value = str(after[i])
        for output, write in (
            (direct, i == 0 and old != new),
            (invalidate, old != new),
            (minimal, before[i] != after[i]),
            (noop, False),
        ):
            output.append({"id": row["id"], "predicted": value if write else "X"})
    return {"no_change": noop, "input_only": direct, "write_all": invalidate, "exact_interpreter": minimal}


def report(record):
    if record["suite"] != "slots":
        raise ValueError("need a slots record")
    part = record["split"]
    worlds = record["worlds"]
    n = record["train_worlds"]
    train = split("train", 73, n, mixed=record.get("mixed_order", False))
    if part == "disjoint":
        seeds = record.get("fresh_seeds", STRICT_SEEDS)
        rows = disjoint(train, worlds, seeds)
        if states(rows) & prior_states(train):
            raise ValueError("arithmetic overlap")
    else:
        seeds = record.get("fresh_seeds", SEEDS[part])
        rows = [r for s in seeds for r in split(part, s, worlds)]
    expected = {r["id"]: r["answer"] for r in rows}
    predictions = controls(rows)
    for arm in ("base", "adapter"):
        values = record[arm]
        if {r["id"]: r["expected"] for r in values} != expected or len(values) != len(expected):
            raise ValueError("wrong rows or targets")
        predictions[arm] = values
    results = {}
    subsets = {"total": set(seeds)}
    if part == "disjoint":
        subsets["ordered"] = set(seeds[: len(seeds) // 2])
        subsets["shuffled"] = set(seeds[len(seeds) // 2 :])
    subsets.update({str(seed): {seed} for seed in seeds})
    for label, included in subsets.items():
        items = [r for r in rows if r["seed"] in included]
        keys = {r["id"] for r in items}
        results[label] = {}
        for arm, values in predictions.items():
            subset = [r for r in values if r["id"] in keys]
            result = apply(items, subset)["counts"]
            result["fields"] = len(items)
            result["field_correct"] = sum(p["predicted"] == expected[p["id"]] for p in subset)
            result["write_histogram"] = dict(Counter(p["predicted"] for p in subset))
            results[label][arm] = result
        correct = results[label]["exact_interpreter"]
        if correct["sheets"] != correct["exact"]:
            raise ValueError("reference simulation failed")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(report(json.loads(args.record.read_text())), indent=2) + "\n")
