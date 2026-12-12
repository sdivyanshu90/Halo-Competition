"""Reconstruct transfer inputs and trace every earlier wrong approval on CPU."""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from amend_check import apply
from amend_compare import pairs, predictions, prior, transfers
from amendments import ACTIONS_OUT, identifier


def replay(folder):
    previous = json.loads((folder.parent.parent / "routing/audit.json").read_text())["adapter"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        docs = [{"id": identifier(p[k]), "text": p[k]} for p in pairs() for k in ("old", "new")]
        (root / "cases.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        for arm in ("base", "adapter"):
            f = arm + ".jsonl"
            (root / f).write_bytes((folder / f).read_bytes())
        scores = transfers(root)
        records = predictions(root, "adapter")
    transition = Counter()
    for row, pred in zip(prior(), previous, strict=True):
        if row["id"] != pred["id"] or row["answer"] != pred["expected"]:
            raise ValueError("earlier responses do not match regenerated invoices")
        program = records[identifier(row["clause"])]
        value = apply(program, row["before"] - row["after"]) if program else None
        correct = value == ACTIONS_OUT["ABCD".index(row["answer"])]
        if pred["predicted"] == "A" and row["answer"] != "A":
            transition["previous_wrong_approvals"] += 1
            transition["corrected_approvals"] += correct
        if pred["predicted"] == row["answer"]:
            transition["previously_correct"] += 1
            transition["now_wrong"] += not correct
        elif correct:
            transition["now_correct"] += 1
    return {"scores": scores, "earlier_decisions": dict(transition)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    sys.stdout.write(json.dumps(replay(cli.parse_args().directory), indent=2) + "\n")
