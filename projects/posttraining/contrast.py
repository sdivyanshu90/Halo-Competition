"""Minimal changes of the action verb reverse a rule's permitted interval."""

import random

from invoices import CLAUSES, decision, generate
from polarity import ADDITIONS, SEEDS
from polarity import split as follow_up

__all__ = ["SEEDS", "decision", "split"]

COMPARISONS = {
    "A": (
        "at most {k}",
        "no greater than {k}",
        "less than or equal to {k}",
        "{k} or less",
        "at or below {k}",
        "no higher than {k}",
    ),
    "B": ("below {k}", "less than {k}", "strictly below {k}", "smaller than {k}", "under {k}", "short of {k}"),
    "C": (
        "at least {k}",
        "{k} or more",
        "at or above {k}",
        "no smaller than {k}",
        "greater than or equal to {k}",
        "no less than {k}",
    ),
    "D": ("above {k}", "over {k}", "greater than {k}", "higher than {k}", "more than {k}", "strictly above {k}"),
}


def contrasted(inclusive, rng, index):
    upper, lower = ("A", "D") if inclusive else ("B", "C")
    subject = rng.choice(
        ["decrease", "reduction", "cut", "drop", "fall", "price drop", "invoice decrease", "markdown"]
    )
    term = rng.choice((upper, lower))
    comparison = rng.choice(COMPARISONS[term])
    positive, negative = rng.choice(
        [("accept", "reject"), ("permit", "forbid"), ("approve", "reject"), ("allow", "disallow")]
    )
    ok, bad = rng.choice(
        [
            ("passes", "fails"),
            ("is allowed", "is forbidden"),
            ("is acceptable", "is unacceptable"),
            ("is valid", "is invalid"),
            ("is accepted", "is rejected"),
        ]
    )
    order = index % 8

    def statement(pass_if):
        what, other = (positive, negative) if pass_if else (negative, positive)
        status, reverse = (ok, bad) if pass_if else (bad, ok)
        if order == 0:
            return f"{what.title()} the invoice if the {subject} is {comparison}. Otherwise {other} it."
        if order == 1:
            return f"{what.title()} any {subject} {comparison}. {other.title()} the remaining cases."
        if order == 2:
            return f"A {subject} {comparison} {status}. Otherwise it {reverse}."
        if order == 3:
            return f"If the {subject} is {comparison}, {what} it. In all other cases, {other} it."
        if order == 4:
            return f"Only a {subject} {comparison} {status}."
        if order == 5:
            return f"The {subject} {status} if it is {comparison}. Otherwise it {reverse}."
        if order == 6:
            return f"{what.title()} the invoice only if the {subject} is {comparison}. Otherwise {other}."
        return f"The rule says to {what} a {subject} {comparison} and {other} all others."

    return statement(term == upper), statement(term == lower)


def compound(inclusive, rng, index):
    subject = rng.choice(["decrease", "reduction", "cut", "drop", "fall", "price drop", "invoice decrease"])
    positive, negative = rng.choice(
        [
            ("passes", "fails"),
            ("is allowed", "is forbidden"),
            ("is accepted", "is rejected"),
            ("is valid", "is invalid"),
        ]
    )
    low, high = rng.choice([("smaller", "larger"), ("lower", "higher")])

    def rule(upper):
        below, above = (positive, negative) if upper else (negative, positive)
        eq = positive if upper == inclusive else negative
        if index % 3 == 0:
            return f"A {subject} of {{k}} {eq}. Any {low} {subject} {below}. Any {high} one {above}."
        if index % 3 == 1:
            return f"A {subject} below {{k}} {below}. Above {{k}} it {above}. At exactly {{k}} it {eq}."
        if inclusive:
            return f"A {subject} above {{k}} {above}. The boundary and {low} values have the opposite result."
        return f"A {subject} below {{k}} {below}. The boundary and {high} values have the opposite result."

    return rule(True), rule(False)


def split(part, seed, worlds):
    if part != "train":
        return follow_up(part, seed, worlds)
    rng = random.Random(f"contrast/{seed}")
    rules = {}
    for incl in (True, False):
        familiar = CLAUSES["train"][incl] + ADDITIONS[incl]
        examples = []
        for index in range(worlds // 2):
            if index % 4 == 0:
                examples.append(familiar[(index // 4) % len(familiar)])
            elif index % 4 == 1:
                examples.append(compound(incl, rng, index // 4))
            else:
                examples.append(contrasted(incl, rng, index // 4 * 2 + index % 2))
        rng.shuffle(examples)
        rules[incl] = examples
    return generate(seed, worlds, rules, (10, 49), boundary_period=12)
