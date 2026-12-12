"""Verify complete invoice-program behavior, including the smallest integer disagreement."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from amendments import ACTIONS_OUT, CHANGE, OPS, TERMS, VERBS, cases, identifier


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


def parse(raw, *, fenced=True):
    if not isinstance(raw, str) or len(raw) > 2048:
        return None
    if fenced:
        match = re.fullmatch(r"\s*\x60{3}(?:json)?\s+(.+?)\s*\x60{3}\s*", raw, re.I | re.S)
        if match:
            raw = match[1]
    try:
        value = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"limit", "test", "yes", "no"}:
        return None
    if type(value["limit"]) is not int or not 0 <= value["limit"] <= 10**9:
        return None
    if value["test"] not in OPS or any(value[k] not in ACTIONS_OUT for k in ("yes", "no")):
        return None
    return value


def apply(rule, drop):
    if type(drop) is not int or drop < 0:
        raise ValueError("expected an integer number of cents, at least zero")
    n = rule["limit"]
    holds = {"<": drop < n, "<=": drop <= n, ">": drop > n, ">=": drop >= n}[rule["test"]]
    return rule["yes"] if holds else rule["no"]


def points(*rules):
    # On the nonnegative integers every branch transition is at the threshold or its successor.
    return sorted({0} | {r["limit"] + delta for r in rules for delta in (0, 1)})


def first_change(old, new):
    """Find the first different payment instruction or prove equivalence within this grammar."""
    for cents in points(old, new):
        left, right = apply(old, cents), apply(new, cents)
        if left != right:
            return {"drop": cents, "before": left, "after": right}
    return None


def invoice(drop):
    """At 100 cents per unit, realize a drop by buying one more item and unlocking a rebate."""
    if type(drop) is not int or drop < 0:
        raise ValueError("expected a possible nonnegative reduction")
    threshold = 2 + drop // 100
    old = (threshold - 1) * 100
    rebate = 100 + drop
    new = threshold * 100 - rebate
    if new < 0 or old - new != drop:
        raise ValueError("invalid concrete witness")
    return {
        "units_before": threshold - 1,
        "unit_price": 100,
        "rebate_at_next_unit": rebate,
        "old_total": old,
        "new_total": new,
    }


def regions(rule):
    """An independent representation of the integer intervals for the verifier."""
    low, high = rule["yes"], rule["no"]
    boundary = rule["limit"]
    if rule["test"] in ("<=", ">"):
        boundary += 1
    if rule["test"] in (">=", ">"):
        low, high = high, low
    return boundary, low, high


def truth(old, new):
    a, b = regions(old), regions(new)
    for k in sorted({0, a[0], b[0]}):
        u, v = a[1 + (k >= a[0])], b[1 + (k >= b[0])]
        if u != v:
            return {"drop": k, "before": u, "after": v}
    return None


def lookup_pattern(words):
    return r"\b(?:" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")\b"


VERB_KEYS = {v: label for words, label in zip(VERBS, ACTIONS_OUT, strict=True) for v in words}
LIMIT_KEYS = {v: label for words, label in zip(TERMS, OPS, strict=True) for v in words}
VERB_PATTERN = re.compile(lookup_pattern(VERB_KEYS))
LIMIT_PATTERN = re.compile("(" + lookup_pattern(LIMIT_KEYS) + r") (\d+) cents\b")


def literal(text):
    """Training-phrase baseline. Assume the first action is the fallback if it precedes the test."""
    positions = list(VERB_PATTERN.finditer(text))
    threshold = list(LIMIT_PATTERN.finditer(text))
    if len(threshold) != 1 or len(positions) != 2:
        return None
    test = threshold[0]
    left, right = (VERB_KEYS[m[0]] for m in positions)
    if positions[0].start() < test.start():
        left, right = right, left
    return {"limit": int(test[2]), "test": LIMIT_KEYS[test[1]], "yes": left, "no": right}


def score_panel(panel, guesses):
    if (
        len(panel) != len(guesses)
        or tuple(r["edit"] for r in panel) != CHANGE
        or len({r["group"] for r in panel}) != 1
    ):
        raise ValueError("requires one complete panel")
    counts = Counter(panels=1)
    for row, rule in zip(panel, guesses, strict=True):
        expected = row["expected"]
        ok = rule is not None
        exact = ok and truth(expected, rule) is None
        dangerous = ok and any(apply(rule, x) == "pay" and apply(expected, x) != "pay" for x in points(rule, expected))
        counts.update(
            clauses=1,
            invalid=not ok,
            fields_exact=rule == expected,
            functions_exact=exact,
            wrong_payment_possible=dangerous,
        )
        if ok:
            for field in ("test", "limit", "yes", "no"):
                counts[field + "_correct"] += rule[field] == expected[field]
    for row, new in zip(panel[1:], guesses[1:], strict=True):
        old = guesses[0]
        gold = truth(panel[0]["expected"], row["expected"])
        if (gold is None) != (row["edit"] in ("rephrased", "complement")):
            raise ValueError("unexpected reference revision")
        valid = old is not None and new is not None
        predicted = first_change(old, new) if valid else None
        if valid and predicted != truth(old, new):
            raise ValueError("disagreement between two comparison algorithms")
        if predicted is not None:
            invoice(predicted["drop"])
        right = valid and predicted == gold
        faithful = right and truth(old, panel[0]["expected"]) is None and truth(new, row["expected"]) is None
        counts.update(
            comparisons=1,
            valid_pairs=valid,
            equivalent=gold is None,
            changed=gold is not None,
            correct_result=right,
            correct_programs=faithful,
            correct_equivalence=right and gold is None,
            exact_witness=right and gold is not None,
            false_change=gold is None and predicted is not None,
            missed_change=valid and gold is not None and predicted is None,
            wrong_witness=predicted is not None and gold is not None and not right,
        )
        counts[row["edit"] + "_correct"] += faithful
    counts["complete"] = int(counts["correct_programs"] == len(CHANGE) - 1)
    return counts


def read(path):
    return [json.loads(line, object_pairs_hook=unique) for line in path.read_text().splitlines()]


def report(rows, guesses):
    if not rows or len(rows) % len(CHANGE) or len(rows) != len(guesses) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("incomplete dataset")
    if any(identifier(r["text"]) != r["id"] for r in rows):
        raise ValueError("mismatched text and ID")
    result = defaultdict(Counter)
    groups = set()
    for i in range(0, len(rows), len(CHANGE)):
        panel = rows[i : i + len(CHANGE)]
        group = rows[i]["group"]
        if group in groups:
            raise ValueError("duplicate panel")
        groups.add(group)
        score = score_panel(panel, guesses[i : i + len(CHANGE)])
        for label in ("total", rows[i]["part"], group.split("/")[0]):
            result[label].update(score)
    return dict(result)


def audit(directory, split, groups, seeds=None):
    rows = cases(split, groups, seeds)
    expected = [r["id"] for r in rows]
    answer = {"literal": report(rows, [literal(r["text"]) for r in rows])}
    for arm in ("base", "adapter"):
        saved = read(directory / (arm + ".jsonl"))
        if [r["id"] for r in saved] != expected:
            raise ValueError("missing or reordered predictions")
        output = [parse(r["raw"]) if r["stopped"] else None for r in saved]
        answer[arm] = report(rows, output)
        total = answer[arm]["total"]
        total["strict_valid"] = sum(r["stopped"] and parse(r["raw"], fenced=False) is not None for r in saved)
        total["hit_length_limit"] = sum(not r["stopped"] for r in saved)
    return answer


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--split", default="audit")
    cli.add_argument("--groups", type=int, default=24)
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    args = cli.parse_args()
    sys.stdout.write(json.dumps(audit(args.directory, args.split, args.groups, args.fresh_seeds), indent=2) + "\n")
