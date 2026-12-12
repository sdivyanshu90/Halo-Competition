"""Test one extra public request against removed exceptions, with the original checkpoint."""

import re

from .fork_report import domain_of
from .forks import CONFIRM, amount, key, messages, panels

WEIGHTS = "sdivyanshu90/specwitness-halo"
PIN = "619dbdbfbcf807bdbdb533349c9502f4dd3bd1ed"
FRESH = [61121, 62311, 63463]
RESERVED = [67231, 68917, 69127]


def paired_inputs(fields, requests):
    """Flip the singleton exception. Leave both other requests in place as consistency checks."""
    a, b = fields[-2:]
    if sorted(int(row[a]) + int(row[b]) for row in requests) != [0, 1, 2]:
        raise ValueError("expected exactly one ordinary, single and double exception")
    index = next(i for i, row in enumerate(requests) if row[a] != row[b])
    other = [row.copy() for row in requests]
    other[index][a], other[index][b] = other[index][b], other[index][a]
    return other, index


def new_memo(row, index):
    """Rewrite exception wording for all new cases, preserving the two mappings and tie clause."""
    forms = [
        "{code} is the destination for any request marked {flag}.",
        "When the {flag} tag appears, route that order to {code}.",
        "Reserve {code} for orders carrying the {flag} tag.",
        "Send an order marked {flag} to {code}.",
    ]
    text = row["revised_policy"]
    for n, flag in enumerate(row["fields"][2:]):
        old = rf"\b{re.escape(flag)} orders use ([A-D] \(\w+\))\."
        text, count = re.subn(
            old,
            lambda match, n=n, flag=flag: forms[(index + index // 4 + n) % len(forms)].format(
                code=match[1], flag=flag
            ),
            text,
        )
        if count != 1:
            raise ValueError("exception sentence not found")
    return dict(row, revised_policy=text, id=key([row["group"], text, row["requests"]])[:16])


def cohort(name):
    if name not in ("field", "fresh", "reserved"):
        raise ValueError("unknown cohort")
    seeds = {"field": CONFIRM["field"], "fresh": FRESH, "reserved": RESERVED}[name]
    for i, row in enumerate(panels("field", 24, seeds=seeds)):
        yield row if name == "field" else new_memo(row, i // 4)


def repeat(row):
    other, index = paired_inputs(row["fields"], row["requests"])
    return dict(row, requests=other, id=key([row["group"], row["revised_policy"], other])[:16]), index


def across(row):
    """Spend the second triple on distinct requests, one on each side plus the omitted flag."""
    names = row["fields"]
    a, b = names[2:]
    flipped, index = paired_inputs(names, row["requests"])
    center = next(r for r in row["requests"] if not r[a] and not r[b])
    total = amount(center, names, row["op"])
    ordinary = [x for x in domain_of(row) if not x[a] and not x[b]]
    requests = [next(r for r in ordinary if amount(r, names, row["op"]) == total + delta) for delta in (-1, 1)]
    # Vary the order using public inputs alone. No access to the implementation or expected results.
    if int(key(row["requests"]), 16) % 2:
        requests.reverse()
    requests.insert(index, flipped[index])
    return dict(row, requests=requests, id=key([row["group"], row["revised_policy"], requests])[:16])


def rotations(row):
    """Use each position once per request. These inputs belong to the last comparison only."""
    extra = across(row)
    for i in (0, 1, 2):
        items = extra["requests"][i:] + extra["requests"][:i]
        yield dict(row, requests=items, id=key([row["group"], row["revised_policy"], items])[:16])


def prompts(*, reserved=False):
    if reserved:
        first = list(cohort("reserved"))
        second = [repeat(row)[0] for row in first]
        extra = [r for row in first for r in rotations(row)]
        return [{"id": row["id"], "messages": messages(row)} for row in first + second + extra]
    first = list(cohort("field")) + list(cohort("fresh"))
    second = [repeat(row)[0] for row in first]
    third = [across(row) for row in first]
    return [{"id": row["id"], "messages": messages(row)} for row in first + second + third]
