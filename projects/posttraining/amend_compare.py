"""Compare a local JSONL of policy pairs or verify the supplemental tests on saved responses."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from amend_check import apply, first_change, invoice, parse, read, truth
from amendments import ACTIONS_OUT, identifier, record
from invoice_notes import NOTES
from routing import SEEDS, split


def prior():
    return [row for seed in SEEDS["audit"] for row in split("audit", seed, 24)]


def pairs():
    rows = prior()
    for i in range(0, len(rows), 6):
        yield {"old": rows[i]["clause"], "new": rows[i + 3]["clause"]}
    for old, _, new, _ in NOTES:
        yield {"old": old, "new": new}


def documents(path):
    seen = {}
    for row in read(path):
        if not isinstance(row, dict) or row.keys() != {"old", "new"}:
            raise ValueError("supply one object per line with old and new keys")
        for side in ("old", "new"):
            text = row[side]
            if not isinstance(text, str) or not text.strip() or len(text) > 2000 or "<|" in text:
                raise ValueError("expected a short plain-text policy")
            uid = identifier(text)
            if seen.setdefault(uid, text) != text:
                raise ValueError("ambiguous content ID")
    if not seen:
        raise ValueError("empty file")
    return [{"id": k, "text": v} for k, v in seen.items()]


def predictions(directory, arm):
    entries = read(directory / (arm + ".jsonl"))
    if [e["id"] for e in entries] != [q["id"] for q in read(directory / "cases.jsonl")]:
        raise ValueError("missing or misaligned predictions")
    return {a["id"]: parse(a["raw"]) if a["stopped"] else None for a in entries}


def compare(directory, path):
    if documents(path) != read(directory / "cases.jsonl"):
        raise ValueError("input policies differ from the evaluated ones")
    model = predictions(directory, "adapter")
    for pair in read(path):
        left, right = (model[identifier(pair[k])] for k in ("old", "new"))
        if left is None or right is None:
            yield {"status": "unreadable", "old": left, "new": right}
            continue
        witness = first_change(left, right)
        yield {
            "status": "change" if witness else "equivalent",
            "old": left,
            "new": right,
            "witness": witness,
            "example": invoice(witness["drop"]) if witness else None,
        }


def transfers(directory):
    rows = prior()
    expected = [{"id": identifier(r[k]), "text": r[k]} for r in pairs() for k in ("old", "new")]
    if expected != read(directory / "cases.jsonl"):
        raise ValueError("expected exactly the published transfer set")
    out = {}
    for arm in ("base", "adapter"):
        answers = predictions(directory, arm)
        totals = Counter()
        solved = []
        for row in rows:
            rule = answers[identifier(row["clause"])]
            action = apply(rule, row["before"] - row["after"]) if rule else None
            expected_action = ACTIONS_OUT["ABCD".index(row["answer"])]
            totals.update(
                decisions=1,
                correct=action == expected_action,
                wrong_approval=action == "pay" and expected_action != "pay",
                invalid=rule is None,
            )
            solved.append(action == expected_action)
        totals["all_six"] = sum(all(solved[i : i + 6]) for i in range(0, len(rows), 6))
        notes = Counter()
        for old, a, new, b in NOTES:
            first = answers[identifier(old)]
            second = answers[identifier(new)]
            left, right = record(*a, "<"), record(*b, "<")
            key = truth(left, right)
            both = first is not None and second is not None
            ok = both and first_change(first, second) == key
            faithful = ok and truth(first, left) is None and truth(second, right) is None
            notes.update(
                examples=1,
                exact_programs=faithful,
                exact_result=ok,
                equivalent=key is None,
                exact_witness=ok and key is not None,
                invalid=not both,
            )
        out[arm] = {"earlier_invoices": dict(totals), "notes": dict(notes)}
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("examples", "compare", "check"))
    cli.add_argument("--directory", type=Path)
    cli.add_argument("--pairs", type=Path)
    args = cli.parse_args()
    if args.operation != "examples" and not args.directory:
        cli.error("--directory is required for a replay")
    if args.operation == "compare" and not args.pairs:
        cli.error("--pairs is required for comparison")
    if args.operation == "check":
        sys.stdout.write(json.dumps(transfers(args.directory), indent=2) + "\n")
        return
    for row in pairs() if args.operation == "examples" else compare(args.directory, args.pairs):
        sys.stdout.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
