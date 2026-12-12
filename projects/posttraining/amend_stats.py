"""Recompute paired panel counts and uncertainty from the full saved generations."""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from amend_check import parse, read, score_panel
from amendments import CHANGE, cases


def paired(directory, split="audit", groups=24, repeats=5000):
    rows = cases(split, groups)
    arms = {}
    for arm in ("base", "adapter"):
        predictions = read(directory / (arm + ".jsonl"))
        if [r["id"] for r in predictions] != [r["id"] for r in rows]:
            raise ValueError("IDs and order must match")
        arms[arm] = [parse(q["raw"]) if q["stopped"] else None for q in predictions]
    width = len(CHANGE)
    differences = defaultdict(list)
    counts = Counter()
    for start in range(0, len(rows), width):
        panel = rows[start : start + width]
        result = {a: score_panel(panel, answers[start : start + width]) for a, answers in arms.items()}
        for edit in CHANGE[1:]:
            x, y = (result[a][edit + "_correct"] for a in ("base", "adapter"))
            counts[("neither", "adapter_only", "base_only", "both")[2 * x + y]] += 1
        delta = result["adapter"]["correct_programs"] - result["base"]["correct_programs"]
        counts["gained_groups" if delta > 0 else "lost_groups" if delta < 0 else "tied_groups"] += 1
        differences[panel[0]["group"].split("/")[0]].append(delta)
    n = len(rows) // width * (width - 1)
    rng = random.Random(521017)
    samples = sorted(
        100 * sum(sum(rng.choices(s, k=len(s))) for s in differences.values()) / n for _ in range(repeats)
    )
    return {
        "counts": dict(counts),
        "gain_pp": 100 * (counts["adapter_only"] - counts["base_only"]) / n,
        "interval_95_pp": [samples[int(0.025 * repeats)], samples[int(0.975 * repeats) - 1]],
        "resamples": repeats,
        "unit": "whole six-clause panels within each case seed",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    sys.stdout.write(json.dumps(paired(cli.parse_args().directory), indent=2) + "\n")
