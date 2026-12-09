"""Score paired saved generations without calling a model."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ACTIONS = {"lookup", "retry", "escalate"}


def records(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row["seed"], row["id"])
        if key in rows:
            raise ValueError("duplicate prediction")
        rows[key] = row
    return rows


def compare(reference, base_path, adapter_path):
    tasks = [json.loads(line) for line in reference.read_text().splitlines()]
    labels = {r["id"]: r["action"] for r in tasks}
    if not labels or len(labels) != len(tasks) or set(labels.values()) - ACTIONS:
        raise ValueError("invalid test case file")
    expected = {(seed, key) for seed in (73, 193, 911) for key in labels}
    summary = {
        "cases": len(labels),
        "groups": len({r["group"] for r in tasks}),
        "seeds": [73, 193, 911],
    }
    for arm, path in (("base", base_path), ("adapter", adapter_path)):
        predictions = records(path)
        if predictions.keys() != expected:
            raise ValueError("expected one prediction per seed and case")
        exact, relaxed, total = Counter(), Counter(), Counter()
        per_action = {action: Counter() for action in sorted(ACTIONS)}
        for (seed, key), row in predictions.items():
            text = row["raw"]
            try:
                value = json.loads(text)
            except ValueError:
                value = None
            target = labels[key]
            if row["target"] != target:
                raise ValueError("prediction and reference targets differ")
            match = value == {"action": target}
            keywords = set(re.findall(r"\b(?:lookup|retry|escalate)\b", text.lower()))
            exact[seed] += match
            relaxed[seed] += keywords == {target}
            total[seed] += 1
            per_action[target]["exact"] += match
            per_action[target]["total"] += 1
        summary[arm] = {
            "exact": sum(exact.values()),
            "single_action_match": sum(relaxed.values()),
            "total": sum(total.values()),
            "exact_by_seed": dict(sorted(exact.items())),
            "by_action": per_action,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "base", "adapter"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.base, args.adapter), indent=2))
