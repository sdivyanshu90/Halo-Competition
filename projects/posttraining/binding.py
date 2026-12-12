"""Interpret action spans and their attachment separately. No match state is given at decode time."""

import re

from routing import ACTIONS, ASK, MENU, NEW_ACTIONS, SEEDS, disposition, identifier, split

__all__ = ["SEEDS", "decode", "questions", "split"]
# A process designer provides a finite command palette. Sort alphabetically so matching
# order cannot convey a command's category. This locator supplies spans only.
VOCABULARY = sorted({s for values in ACTIONS.values() for s in values} | set(NEW_ACTIONS.values()))
LOCATE = re.compile(r"\b(?:" + "|".join(map(re.escape, VOCABULARY)) + r")\b")


def prompts(clause):
    spans = list(LOCATE.finditer(clause))
    if len(spans) != 2:
        raise ValueError("expected exactly two command spans")
    marked = [clause[: m.start()] + "[" + m.group() + "]" + clause[m.end() :] for m in spans]
    masked = (
        clause[: spans[0].start()]
        + "[first]"
        + clause[spans[0].end() : spans[1].start()]
        + "[second]"
        + clause[spans[1].end() :]
    )
    queries = [
        f"{ASK['comparison']}\nInvoice policy: {clause}\nNumeric test:",
        f"Read the instruction: {masked}\nWhen the numeric condition holds, which command applies? A first, B second. Answer:",
        *(f"{MENU.strip()}\nInvoice policy: {s}\nClassify just the command between brackets:" for s in marked),
    ]
    for i, text in enumerate(queries):
        token = identifier(text)
        yield i, token, f"Case {token}. {text}"


def questions(examples):
    # Only the supervision builder has access to the three rule labels.
    labels = {s: k for k, strings in ACTIONS.items() for s in strings}
    labels.update({s: k for k, s in NEW_ACTIONS.items()})
    cases = {}
    for row in examples:
        clause = row["clause"]
        op, yes, no = row["fields"]
        a, b = [labels[match.group()] for match in LOCATE.finditer(clause)]
        if {a, b} != {yes, no} or a == b:
            raise ValueError("policy disagrees with its specification")
        answers = [op, "A" if a == yes else "B", a, b]
        for i, uid, text in prompts(clause):
            if uid in cases:
                if (cases[uid]["answer"], cases[uid]["prompt"]) != (answers[i], text):
                    raise ValueError("conflicting task labels")
                continue
            cases[uid] = {
                "id": uid,
                "prompt": text,
                "answer": answers[i],
                "group": row["group"],
                "seed": row["seed"],
                "field": i,
                "images": [],
            }
    return list(cases.values())


def decode(examples, predictions):
    by_id = {r["id"]: r["predicted"] for r in predictions}
    expected = {uid for row in examples for _, uid, _ in prompts(row["clause"])}
    if set(by_id) != expected or len(by_id) != len(predictions):
        raise ValueError("incomplete action predictions")
    out = []
    for row in examples:
        op, first, a, b = [by_id[key] for _, key, _ in prompts(row["clause"])]
        parts = [op, a, b] if first == "A" else [op, b, a]
        decision = disposition(row["before"] - row["after"], row["limit"], parts) if first in "AB" else "invalid"
        out.append(
            {
                "id": row["id"],
                "seed": row["seed"],
                "group": row["group"],
                "side": row["side"],
                "parts": parts,
                "expected_parts": row["fields"],
                "predicted": decision,
                "expected": row["answer"],
            }
        )
    return out
