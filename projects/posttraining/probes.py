"""Parse each unique invoice clause with two binary membership questions."""

import hashlib
import re

from contrast import SEEDS, decision, split

__all__ = ["SEEDS", "decode", "questions", "split"]

MEMBERSHIP = {"YY": "A", "YN": "B", "NY": "C", "NN": "D"}
PROBES = ("strictly below", "exactly equal to")


def make_probe(clause, relation):
    """Identifiers and prompts depend only on the visible clause and question."""
    rule = re.sub(r"\d+", "K", clause)
    prompt = f"Rule: {rule}\nIs a decrease {relation} K permitted? Y means permitted, N means forbidden.\nAnswer:"
    uid = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    return uid, f"Case {uid}. {prompt}"


def questions(examples):
    """Remove repeated rule templates before any model call."""
    selected = {}
    for row in examples:
        for i, relation in enumerate(PROBES):
            uid, prompt = make_probe(row["clause"], relation)
            answer = "Y" if row["answer"] in ("AB", "AC")[i] else "N"
            if uid in selected:
                if (selected[uid]["prompt"], selected[uid]["answer"]) != (prompt, answer):
                    raise ValueError(f"Ambiguous probe {uid}")
                continue
            selected[uid] = {
                "id": uid,
                "prompt": prompt,
                "answer": answer,
                "images": [],
                "seed": row["seed"],
                "group": row["group"],
            }
    return list(selected.values())


def decode(examples, predictions):
    """Apply the predicted range to each measured decrease without consulting a gold field."""
    answers = {r["id"]: r["predicted"] for r in predictions}
    if len(answers) != len(predictions):
        raise ValueError("Repeated probe output")
    result = []
    for row in examples:
        membership = "".join(answers[make_probe(row["clause"], relation)[0]] for relation in PROBES)
        operator = MEMBERSHIP[membership]
        violation = decision(row, operator)
        result.append(
            {
                "id": row["id"],
                "seed": row["seed"],
                "group": row["group"],
                "choice_predicted": operator,
                "predicted": violation,
                "choice_expected": row["answer"],
                "expected": row["decision"],
            }
        )
    return result
