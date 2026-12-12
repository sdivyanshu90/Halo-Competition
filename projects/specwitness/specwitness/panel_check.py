"""Recompute controls and paired uncertainty from the unedited JSONL replies."""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .fork_report import aggregate, inspect, judge, parse, prefix_check, read, summary
from .forks import CONFIRM, panels, target


def confirmed(groups=24):
    return [row for part, seeds in CONFIRM.items() for row in panels(part, groups, seeds=seeds)]


def paired(rows, predictions, repeats=5000):
    groups = defaultdict(list)
    if set(predictions) != {"base", "adapter"} or any(len(predictions[k]) != len(rows) for k in predictions):
        raise ValueError("expected paired arms")
    tags = defaultdict(Counter)
    for i, row in enumerate(rows):
        regression, _ = inspect(row)
        outcomes = []
        for k in ("base", "adapter"):
            pred = predictions[k][i]
            if pred["id"] != row["id"]:
                raise ValueError("unpaired outputs")
            parsed = parse(pred["raw"]) or [None] * 3
            check = judge(row, pred["raw"], regression)
            outcomes.append(check["clean_verdicts"])
            for x, p, y in zip(row["requests"], parsed, target(row), strict=True):
                flags = sum(x[col] for col in row["fields"][2:])
                tag = "tie" if flags == 2 else "one_flag" if flags else "ordinary"
                tags[k][tag + "_cases"] += 1
                tags[k][tag + "_errors"] += p != y
        groups[row["group"]].append(tuple(outcomes))
    if any(len(vals) != 4 for vals in groups.values()) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("need distinct complete panels")
    comparisons = Counter()
    delta = defaultdict(list)
    for group, items in groups.items():
        for left, right in items:
            comparisons[["neither", "gain", "loss", "both"][left * 2 + right]] += 1
        gap = sum(right - left for left, right in items)
        comparisons["positive" if gap > 0 else "negative" if gap < 0 else "tied"] += 1
        delta[group.split("/")[0]].append(gap)
    rng = random.Random(7321)
    samples = sorted(
        100 * sum(sum(rng.choices(v, k=len(v))) for v in delta.values()) / len(rows) for _ in range(repeats)
    )
    return {
        "paired": dict(comparisons),
        "assertions": {k: dict(v) for k, v in tags.items()},
        "gain_pp": 100 * (comparisons["gain"] - comparisons["loss"]) / len(rows),
        "resampled_95_pp": [samples[int(repeats * 0.025)], samples[int(repeats * 0.975) - 1]],
        "resamples": repeats,
        "unit": "whole panels within each case seed",
    }


def audit(directory, groups=24):
    examples = confirmed(groups)
    field = [i for i, r in enumerate(examples) if r["part"] == "field"]
    selected = [examples[i] for i in field]
    answers = {arm: read(directory / (arm + ".jsonl")) for arm in ("base", "adapter")}
    scores = aggregate(examples, answers)
    variants = {}
    for key in ("missing_guard", "other_missing_guard"):
        variants[key] = {arm: summary(selected, [pred[i] for i in field], source=key) for arm, pred in answers.items()}
    return {
        "scores": scores,
        "paired": paired(examples, answers),
        "budgets": prefix_check(examples, answers),
        "removed_guards": variants,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--groups", type=int, default=24)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.directory, args.groups), indent=2) + "\n")
