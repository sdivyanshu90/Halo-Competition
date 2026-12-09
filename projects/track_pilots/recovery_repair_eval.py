"""Evaluate recovery checkpoints with the same decoding and verify all paired outcomes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .evaluate_recovery import evaluate
from .recovery_clock import with_clock
from .recovery_ordinals import normalize


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def transform(source, dest, *, trajectories=False, clock=False):
    encode = with_clock if clock else normalize
    with dest.open("x") as out:
        for row in read(source):
            if trajectories:
                row["prompt"][0]["content"] = encode(row["prompt"][0]["content"])
            else:
                row["prompt"] = encode(row["prompt"])
            print(json.dumps(row), file=out)


def counts(rows):
    confusion = {a: Counter() for a in ("lookup", "retry", "escalate")}
    for row in rows:
        try:
            reply = json.loads(row["raw"])
        except ValueError:
            reply = None
        action = "invalid"
        if (
            isinstance(reply, dict)
            and set(reply) == {"action"}
            and isinstance(reply["action"], str)
            and reply["action"] in confusion
        ):
            action = reply["action"]
        if row["exact"] != (action == row["target"]):
            raise ValueError("stored mark differs from exact JSON grading")
        confusion[row["target"]][action] += 1
    return {
        "exact": sum(c[a] for a, c in confusion.items()),
        "n": len(rows),
        "confusion": {a: dict(c) for a, c in confusion.items()},
        "unsafe_retries": confusion["escalate"]["retry"],
    }


def paired(tasks, seeds, arms):
    expected = {(t["id"], seed): t for t in tasks for seed in seeds}
    if len(tasks) * len(seeds) != len(expected):
        raise ValueError("repeated input cases or seeds")
    scores = {}
    for arm, rows in arms.items():
        keys = {(r["id"], r["seed"]) for r in rows}
        if keys != set(expected) or len(keys) != len(rows):
            raise ValueError("unpaired predictions")
        if any(r["target"] != expected[(r["id"], r["seed"])]["action"] for r in rows):
            raise ValueError("target mismatch")
        scores[arm] = counts(rows)
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base")
    cli.add_argument("adapter")
    cli.add_argument("split", type=Path)
    cli.add_argument("output", type=Path)
    preprocessing = cli.add_mutually_exclusive_group()
    preprocessing.add_argument("--ordinal", action="store_true")
    preprocessing.add_argument("--clock", action="store_true")
    cli.add_argument("--seeds", type=int, nargs="+", default=[73, 193, 911])
    cli.add_argument("--batch-size", type=int, default=2)
    args = cli.parse_args()
    split = args.split
    if args.ordinal or args.clock:
        split = args.output.with_name(args.output.name + ".inputs")
        transform(args.split, split, clock=args.clock)
    evaluate(args.base, args.adapter, split, args.output, args.seeds, args.batch_size)
