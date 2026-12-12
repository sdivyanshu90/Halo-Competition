"""Offline policy replay, ambiguity checks and a literal command parser for CounterProof."""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from routing import ACTIONS, CONDITIONS, PARTS, SEEDS, decode, disposition, prompts, questions, split


def phrases(items):
    return {text: label for label, words in items.items() for text in words}


VERBS = phrases(ACTIONS)
OPERATORS = phrases(CONDITIONS)
VERB = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(VERBS, key=len, reverse=True))) + r")\b")
OPERATOR = re.compile(r"\b(" + "|".join(map(re.escape, sorted(OPERATORS, key=len, reverse=True))) + r") (?=\d+\b)")


def literal(text):
    """Use exact training vocabulary. Treat a command before the comparison as a default."""
    verbs = list(VERB.finditer(text))
    operators = list(OPERATOR.finditer(text))
    if len(verbs) != 2 or len(operators) != 1:
        return None
    op = operators[0]
    a, b = (VERBS[v.group()] for v in verbs)
    if verbs[0].start() < op.start():
        a, b = b, a
    return [OPERATORS[op.group(1)], a, b]


def review(fields, probabilities):
    # A two-outcome policy must not collapse to just one action.
    if fields[1] == fields[2]:
        return True
    return probabilities is not None and min(probabilities) < 0.95


def measure(invoices, fields, prob=None):
    totals = Counter()
    groups = []
    for i in range(0, len(invoices), 6):
        rows = invoices[i : i + 6]
        programs = fields[i : i + 6]
        if len(rows) != 6 or len({(x["seed"], x["group"]) for x in rows}) != 1:
            raise ValueError("incomplete policy pair")
        group = Counter(groups=1)
        for j in (0, 3):
            first = rows[j]
            program = programs[j]
            if not all(program == p for p in programs[j : j + 3]):
                raise ValueError("predicted fields depend on invoice")
            match = program == first["fields"]
            group.update(clauses=1, exact_program=match, parsed=program is not None)
            if program:
                group["collapse"] += program[1] == program[2]
                for idx, name in enumerate(("operator", "on_match", "on_miss")):
                    group[name] += program[idx] == first["fields"][idx]
            checks = []
            refuse = not program or review(program, prob[first["clause"]] if prob is not None else None)
            for row in rows[j : j + 3]:
                units, price = row["units"], row["unit_price"]
                old = (units - 1) * price
                new = units * price - row["rebate"]
                drop = old - new
                if (old, new, drop) != (row["before"], row["after"], row["drop"]):
                    raise ValueError("invoice trace does not add up")
                guess = disposition(drop, row["limit"], program) if program else None
                ok = guess == row["answer"]
                checks.append(ok)
                group.update(
                    decisions=1,
                    correct=ok,
                    equality_correct=ok and drop == row["limit"],
                    incorrect_payment=guess == "A" and not ok,
                    reviewed=refuse,
                    retained=not refuse,
                    retained_correct=ok and not refuse,
                    retained_incorrect_payment=guess == "A" and not ok and not refuse,
                )
            group["all_three"] += all(checks)
        group["complete"] = int(group["correct"] == 6)
        totals.update(group)
        groups.append(group)
    return totals


def report(record):
    if record["suite"] != "routing":
        raise ValueError("routing predictions required")
    split_name = record["split"]
    seeds = record.get("fresh_seeds", SEEDS[split_name])
    invoices = [r for s in seeds for r in split(split_name, s, record["worlds"])]
    tasks = questions(invoices)
    expected = {r["id"]: r["answer"] for r in tasks}
    runs = {"literal": ([literal(r["clause"]) for r in invoices], None)}
    for arm in ("base", "adapter"):
        raw = record["probes"][arm]
        if {r["id"]: r["expected"] for r in raw} != expected:
            raise ValueError("wrong question IDs or targets")
        if any(p["predicted"] not in ("A", "B", "C", "D") for p in raw):
            raise ValueError("unknown label")
        decoded = decode(invoices, raw)
        if decoded != record[arm]:
            raise ValueError("decisions disagree with stored responses")
        confidence = None
        if any("choice_probability" in p for p in raw):
            by_id = {p["id"]: p["choice_probability"] for p in raw}
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in by_id.values()):
                raise ValueError("invalid probability")
            confidence = {c: [by_id[uid] for _, uid, _ in prompts(c)] for c in {r["clause"] for r in invoices}}
        runs[arm] = ([r["parts"] for r in decoded], confidence)
    groups = {"total": set(seeds)}
    if split_name == "audit":
        groups.update({k: set(SEEDS[k]) for k in PARTS})
    groups.update({str(s): {s} for s in seeds})
    result = {}
    for label, sub in groups.items():
        idx = [j for j, row in enumerate(invoices) if row["seed"] in sub]
        result[label] = {
            arm: measure([invoices[i] for i in idx], [fields[i] for i in idx], probs)
            for arm, (fields, probs) in runs.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(report(json.loads(args.record.read_text())), indent=2) + "\n")
