"""Attach a clock observation derived only from elapsed time and key lifetime."""

import re

from .recovery_ordinals import normalize

MINUTES = r"(?:minutes?|mins?)"
NUM = re.compile(r"(?<![\w.\-])\d+(?![\w.]\d)")
AFTER = re.compile(r"^\s*[- ]?\s*" + MINUTES + r"\b", re.IGNORECASE)
BEFORE = re.compile(r"\b" + MINUTES + r"\s*[:=]?\s*$", re.IGNORECASE)
CLAUSE = re.compile(r"[.;!?\n]|\band\b", re.IGNORECASE)
AGE = re.compile(r"\b(?:old|ago|age|elapsed|since)\b", re.IGNORECASE)
LIFETIME = re.compile(
    r"\b(?:validity|lifetime|expiry|expires?|expiring|duration|window|valid)\b",
    re.IGNORECASE,
)


def clock_observation(prompt):
    """Return None for unsupported or ambiguous input. No action policy runs here."""
    # Mixed units, fractions and signed time quantities need a typed clock input.
    if re.search(
        r"\b\d+\s*[- ]?(?:hours?|seconds?|days?|milliseconds?)\b|\b(?:hours?|seconds?|days?|milliseconds?)\s*[:=]?\s*\d+|(?:-\d|\d\.\d)",
        prompt,
        re.IGNORECASE,
    ):
        return None
    measurements = []
    for clause in CLAUSE.split(prompt):
        numbers = list(NUM.finditer(clause))
        declared_minutes = len(numbers) == 1 and re.search(
            r"\bminutes?\b[^:]{0,50}:", clause, re.IGNORECASE
        )
        for match in numbers:
            if not (
                declared_minutes
                or AFTER.search(clause[match.end() :])
                or BEFORE.search(clause[: match.start()])
            ):
                continue
            age = bool(AGE.search(clause))
            life = bool(LIFETIME.search(clause))
            role = (
                "age" if age and not life else "lifetime" if life and not age else None
            )
            measurements.append((int(match.group()), role))
    if len(measurements) != 2:
        return None
    (first, a), (second, b) = measurements
    if a == b:
        return None
    if a == "lifetime" or b == "age":
        first, second = second, first
    return "live" if first < second else "expired"


def with_clock(prompt):
    status = clock_observation(prompt)
    if status is None:
        return normalize(prompt)
    return (
        normalize(prompt)
        + "\nClock observation for the request key: "
        + status.upper()
        + "."
    )
