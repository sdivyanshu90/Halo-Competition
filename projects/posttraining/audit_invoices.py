"""Recompute the public CounterProof scores from the released predictions, offline."""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import actions
import invoices
import polarity

EVIDENCE = Path(__file__).parent / "evidence/gpt/v2"
SUITES = {"development": ("dev", 12), "heldout": ("test", 36), "challenge": ("challenge", 12), "fresh": ("test", 36)}


def cases(name):
    if name == "actions":
        return [row for seed in actions.SEEDS["test"] for row in actions.split("test", seed, 48)]
    module = polarity if name == "fresh" else invoices
    split, count = SUITES[name]
    return [row for seed in module.SEEDS[split] for row in module.split(split, seed, count)]


def score(rows, predictions):
    """Check every answer, including operator errors which leave a decision unchanged."""
    by_id = {r["id"]: r for r in rows}
    if not len(rows) == len(by_id) == len(predictions) or by_id.keys() != {p["id"] for p in predictions}:
        raise ValueError("Predictions must cover the case IDs exactly once")
    counts = Counter()
    groups = defaultdict(list)
    consistent = defaultdict(set)
    for item in predictions:
        row = by_id[item["id"]]
        chosen = item["choice_predicted"]
        decision = invoices.decision({"drop": row["drop"], "limit": row["limit"]}, chosen)
        if (
            row["answer"] != item["choice_expected"]
            or row["decision"] != item["expected"]
            or decision != item["predicted"]
            or row["group"] != item["group"]
            or row["seed"] != item["seed"]
        ):
            raise ValueError(f"Inconsistent record for {row['id']}")
        ok = decision == row["decision"]
        counts["operator_correct"] += chosen == row["answer"]
        counts["decisions_correct"] += ok
        counts["rows"] += 1
        counts["wrong_operator_correct_decision"] += ok and chosen != row["answer"]
        if row["limit"] == row["drop"]:
            counts["at_boundary"] += 1
            counts["at_boundary_correct"] += ok
        if "choice_probability" in item:
            prob = item["choice_probability"]
            if not 0.25 <= prob <= 1:
                raise ValueError("Invalid top probability across four choices")
            if prob >= 0.95:
                counts["at_least_95"] += 1
                counts["at_least_95_correct"] += ok
        key = row["seed"], row["group"]
        groups[key].append(ok)
        consistent[key, row["clause"]].add(chosen)
    if any(len(block) != 4 for block in groups.values()):
        raise ValueError("Expected two complementary clauses crossed with two traces")
    counts["groups"] = len(groups)
    counts["complete_groups"] = sum(map(all, groups.values()))
    counts["consistent_operator_pairs"] = sum(len(s) == 1 for s in consistent.values())
    counts["operator_pairs"] = len(consistent)
    return dict(counts)


def audit():
    report = {}
    seen = set()
    training = invoices.split("train", 73, 144)
    for name in ["training", *SUITES, "actions"]:
        rows = training if name == "training" else cases(name)
        templates = {re.sub(r"\d+", "K", row["clause"]) for row in rows}
        if not seen.isdisjoint(templates):
            raise ValueError("Clause template crosses a split boundary")
        seen.update(templates)
        if name == "training":
            continue
        if name == "actions":
            for mode in ("raw", "factored"):
                filename = name + "-" + mode
                raw = json.loads((EVIDENCE / (filename + ".json")).read_text())
                for arm in ("base", "adapter"):
                    if mode == "factored" and actions.decode(rows, raw["probes"][arm]) != raw[arm]:
                        raise ValueError("Stored decisions disagree with the operator and action")
                report[filename] = {
                    "clause_templates": len(templates),
                    **{arm: score(rows, raw[arm]) for arm in ("base", "adapter")},
                }
            continue
        raw = json.loads((EVIDENCE / (name + ".json")).read_text())
        report[name] = {
            "clause_templates": len(templates),
            **{arm: score(rows, raw[arm]) for arm in ("base", "adapter")},
        }
    return report


if __name__ == "__main__":
    json.dump(audit(), sys.stdout, indent=2)
    sys.stdout.write("\n")
