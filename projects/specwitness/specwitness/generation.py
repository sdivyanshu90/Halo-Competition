"""Synthetic business-rule families and their controlled candidate edits."""

import hashlib
import json
import random
from dataclasses import dataclass

from .oracle import reference
from .specification import Domain, Field, Program, refactor, render, same

FAMILIES = {
    "train": ("shipping", "discount"),
    "dev": ("inventory", "scheduling"),
    "test": ("subscription", "delivery"),
}
VARIANTS = ("correct", "counterfactual", "operator", "compound",
            "correct_refactor", "faulty_refactor")
ADDITIONAL_TRAIN_FAMILIES = ("warranty", "quality", "expense", "membership")
CHALLENGE_FAMILIES = ("museum", "rental")
TRANSFER_FAMILIES = ("freight", "royalties")


def integers(name, start, stop):
    return Field(name, tuple(range(start, stop + 1)))


def boolean(name):
    return Field(name, (False, True))


def task_shape(family, cutoff):
    match family:
        case "shipping":
            return (
                Domain((integers("subtotal", cutoff - 8, cutoff + 8), boolean("premium"))),
                {"premium": "Premium orders ship free.", "shipping_minimum":
                 "Standard orders ship free at a subtotal of at least {n}. Otherwise shipping costs 8."},
                "0 if premium or subtotal >= {n} else 8",
                "0 if premium or subtotal > {n} else 8",
                "0 if subtotal > {n} else 8",
            )
        case "discount":
            return (
                Domain((integers("units", cutoff - 8, cutoff + 8), boolean("clearance"))),
                {"clearance": "Clearance orders receive zero discount.", "bulk":
                 "Other orders receive zero below {n} units and 2 per unit from the {n}th unit onward."},
                "0 if clearance or units < {n} else (units - {n} + 1) * 2",
                "0 if clearance or units <= {n} else (units - {n} + 1) * 2",
                "0 if units <= {n} else (units - {n} + 1) * 3",
            )
        case "inventory":
            return (
                Domain((integers("stock", cutoff - 6, cutoff + 12), integers("reserved", 0, 9),
                        Field("state", ("normal", "frozen")))),
                {"frozen": "Frozen inventory returns hold regardless of stock.", "reorder":
                 "Otherwise return order when stock minus reserved units is below {n}, or ready."},
                "'hold' if state == 'frozen' else 'order' if stock - reserved < {n} else 'ready'",
                "'hold' if state == 'frozen' else 'order' if stock - reserved <= {n} else 'ready'",
                "'order' if stock + reserved <= {n} else 'ready'",
            )
        case "scheduling":
            return (
                Domain((integers("start", cutoff - 12, cutoff + 3), integers("duration", 1, 9),
                        boolean("holiday"))),
                {"holiday": "On holidays return closed.", "finish":
                 "Otherwise return same_day when start plus duration is at most {n}, or next_day."},
                "'closed' if holiday else 'same_day' if start + duration <= {n} else 'next_day'",
                "'closed' if holiday else 'same_day' if start + duration < {n} else 'next_day'",
                "'same_day' if start + duration * 2 < {n} else 'next_day'",
            )
        case "subscription":
            return (
                Domain((integers("failed_days", cutoff - 8, cutoff + 8),
                        Field("state", ("active", "paused", "trial")), boolean("grace"))),
                {"pause": "Paused subscriptions stay paused.", "trial": "Trial subscriptions stay trial.",
                 "expiry": "An active subscription expires at {n} or more failed days unless it has grace. "
                 "Return expired when it expires and active otherwise."},
                "'paused' if state == 'paused' else 'trial' if state == 'trial' else "
                "'expired' if failed_days >= {n} and not grace else 'active'",
                "'paused' if state == 'paused' else 'trial' if state == 'trial' else "
                "'expired' if failed_days > {n} and not grace else 'active'",
                "'paused' if state == 'paused' else 'expired' if failed_days > {n} else 'active'",
            )
        case "delivery":
            return (
                Domain((integers("distance", cutoff // 2 - 9, cutoff // 2 + 5),
                        integers("weight", 1, 13), boolean("oversize"))),
                {"oversize": "Oversize orders always ship as freight.", "consolidation":
                 "For other orders return consolidate when twice the distance plus weight is exactly {n}. "
                 "Return standard otherwise."},
                "'freight' if oversize else 'consolidate' if distance * 2 + weight == {n} else 'standard'",
                "'freight' if oversize else 'consolidate' if distance * 2 + weight == {n} + 1 else 'standard'",
                "'consolidate' if distance * 2 + weight == {n} + 1 else 'standard'",
            )
        case "warranty":
            return (
                Domain((integers("months", cutoff - 12, cutoff + 4), integers("repairs", 0, 5),
                        boolean("receipt"))),
                {"receipt": "Without a receipt return manual_review.",
                 "wear": "With a receipt, return covered if months plus twice repairs is below {n}. "
                 "Return expired otherwise."},
                "'manual_review' if not receipt else 'covered' if months + 2 * repairs < {n} else 'expired'",
                "'manual_review' if not receipt else 'covered' if months + 2 * repairs <= {n} else 'expired'",
                "'covered' if months + repairs * 3 <= {n} else 'expired'",
            )
        case "quality":
            return (
                Domain((integers("score", cutoff - 8, cutoff + 8), integers("defects", 0, 4),
                        Field("grade", ("standard", "sample", "sealed")))),
                {"sample": "For a sample return archive. For a sealed batch return sealed.",
                 "quality": "For a standard batch, return pass if the score is at least {n} "
                 "and there are at most two defects. Otherwise return recheck."},
                "'archive' if grade == 'sample' else 'sealed' if grade == 'sealed' else "
                "'pass' if score >= {n} and defects <= 2 else 'recheck'",
                "'archive' if grade == 'sample' else 'sealed' if grade == 'sealed' else "
                "'pass' if score > {n} and defects <= 2 else 'recheck'",
                "'archive' if grade == 'sample' else 'pass' if score > {n} or defects <= 2 else 'recheck'",
            )
        case "expense":
            return (
                Domain((integers("fare", cutoff - 12, cutoff + 6), integers("fee", 0, 9),
                        Field("payment", ("personal", "company")))),
                {"company": "A company-paid expense is reimbursed 0.",
                 "cap": "For a personal expense, reimburse the fare plus the fee up to a maximum of {n}."},
                "0 if payment == 'company' else fare + fee if fare + fee < {n} else {n}",
                "0 if payment == 'company' else fare + fee if fare + fee < {n} else {n} + 1",
                "fare + fee if fare - fee < {n} else {n} + 1",
            )
        case "membership":
            return (
                Domain((integers("visits", cutoff - 9, cutoff + 9), integers("credits", 0, 6),
                        Field("level", ("regular", "founder")))),
                {"founder": "Founders always receive 9 points.",
                 "activity": "Regular members get 4 points if visits minus credits is at least {n}, "
                 "and 1 point otherwise."},
                "9 if level == 'founder' else 4 if visits - credits >= {n} else 1",
                "9 if level == 'founder' else 4 if visits - credits > {n} else 1",
                "4 if visits + credits > {n} else 1",
            )
        case "museum":
            return (
                Domain((integers("adults", 5, 140), integers("children", 0, 11),
                        Field("group_type", ("visitor", "tour")))),
                {"tour": "A tour returns guided.",
                 "room": "For other groups, return shared_room when twice the adults plus "
                 "the children is at most {n}. Otherwise return separate_rooms."},
                "'guided' if group_type == 'tour' else "
                "'shared_room' if 2 * adults + children <= {n} else 'separate_rooms'",
                "'guided' if group_type == 'tour' else "
                "'shared_room' if 2 * adults + children < {n} else 'separate_rooms'",
                "'shared_room' if adults + children < {n} else 'separate_rooms'",
            )
        case "rental":
            return (
                Domain((integers("days", 5, 140), integers("service_fee", 0, 10), boolean("canceled"))),
                {"canceled": "Canceled rentals cost 0.",
                 "cap": "Charge 3 per day plus the service fee for an active rental, "
                 "with a maximum total charge of {n}."},
                "0 if canceled else 3 * days + service_fee if 3 * days + service_fee < {n} else {n}",
                "0 if canceled else 3 * days + service_fee if 3 * days + service_fee < {n} else {n} - 1",
                "2 * days + service_fee if 2 * days + service_fee < {n} else {n} - 1",
            )
        case "freight":
            return (
                Domain((integers("gross", 5, 140), integers("crate", 0, 4),
                        Field("permit", ("ordinary", "inspection", "waiver")))),
                {"permit": "A shipment marked inspection goes to review. A waiver always returns clear.",
                 "scale": "Ordinary loads qualify for express if gross minus twice the crate weight "
                 "is at least {n}. Below that threshold return queue."},
                "'review' if permit == 'inspection' else 'clear' if permit == 'waiver' else "
                "'express' if gross - 2 * crate >= {n} else 'queue'",
                "'review' if permit == 'inspection' else 'clear' if permit == 'waiver' else "
                "'express' if gross - 2 * crate > {n} else 'queue'",
                "'review' if permit == 'inspection' else 'express' if gross - crate > {n} else 'queue'",
            )
        case "royalties":
            return (
                Domain((integers("units", 5, 140), integers("returns", 0, 4), boolean("void"))),
                {"void": "A void contract pays 0.",
                 "minimum": "Other contracts pay twice the difference between units and returns, "
                 "subject to a guaranteed minimum payment of {n}."},
                "0 if void else 2 * (units - returns) if 2 * (units - returns) > {n} else {n}",
                "0 if void else 2 * (units - returns) if 2 * (units - returns) > {n} else {n} + 1",
                "2 * units - returns if 2 * units - returns > {n} else {n} + 1",
            )
    raise ValueError(f"unknown family: {family}")


def digest(value):
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


@dataclass(frozen=True)
class Task:
    family: str
    cutoff: int
    variant: str
    direction: int = 0

    @property
    def id(self):
        values = [self.family, self.cutoff, self.variant]
        if self.direction:
            values.append(self.direction)
        return digest(values)[:24]

    @property
    def group(self):
        return f"{self.family}/{self.cutoff}"

    @property
    def old_cutoff(self):
        if self.family in CHALLENGE_FAMILIES + TRANSFER_FAMILIES:
            return self.cutoff
        return self.cutoff + (self.direction or -2)

    @property
    def revised_cutoff(self):
        if self.family in CHALLENGE_FAMILIES + TRANSFER_FAMILIES:
            return self.cutoff - self.direction if self.variant == "counterfactual" else self.nominal_cutoff
        shift = 2 * self.direction if self.direction else 1
        return self.cutoff + shift if self.variant == "counterfactual" else self.cutoff

    @property
    def nominal_cutoff(self):
        return self.cutoff + self.direction if self.family in CHALLENGE_FAMILIES + TRANSFER_FAMILIES else self.cutoff

    def private(self):
        row = {"id": self.id, "family": self.family, "cutoff": self.cutoff, "variant": self.variant}
        if self.direction:
            row["direction"] = self.direction
        return row

    def materialize(self):
        domain, rules, clean, altered, compound = task_shape(self.family, self.cutoff)
        if self.direction:
            leading, *remaining = domain.fields
            domain = Domain((integers(leading.name, 5, 140), *remaining))
        correct = clean.format(n=self.nominal_cutoff)
        operator = altered.format(n=self.nominal_cutoff)
        candidate = {
            "correct": correct,
            "counterfactual": correct,
            "operator": operator,
            "compound": compound.format(n=self.nominal_cutoff),
            "correct_refactor": refactor(correct),
            "faulty_refactor": refactor(operator),
        }[self.variant]
        fields = tuple(field.name for field in domain.fields)
        old_code = render(fields, clean.format(n=self.old_cutoff))
        candidate_code = render(fields, candidate)
        public = {
            "old_spec": {key: value.format(n=self.old_cutoff) for key, value in rules.items()},
            "revised_spec": {key: value.format(n=self.revised_cutoff) for key, value in rules.items()},
            "original_code": old_code,
            "candidate_code": candidate_code,
            "valid_inputs": [field.public() for field in domain.fields],
            "output_type": "integer" if self.family in (
                "shipping", "discount", "expense", "membership", "rental", "royalties"
            ) else "string",
        }
        return domain, public, Program.parse(old_code, fields), Program.parse(candidate_code, fields)

    def outcome(self, inputs, old_program, candidate_program):
        old_expected, _ = reference(self.family, self.old_cutoff, inputs)
        expected, requirement = reference(self.family, self.revised_cutoff, inputs)
        old_actual, actual = old_program(inputs), candidate_program(inputs)
        return outcome(old_expected, expected, old_actual, actual, requirement)


def outcome(old_expected, expected, old_actual, actual, requirement):
    changed = not same(old_expected, expected)
    old_correct = same(old_actual, old_expected)
    if same(actual, expected):
        category = "intended_change" if changed else "conforming"
    elif old_correct:
        category = "missed_revision" if changed else "preserved_rule_regression"
    elif same(actual, old_actual) and not changed:
        category = "persistent_defect"
    else:
        category = "other_preexisting_error"
    return {"old_expected": old_expected, "expected": expected, "old_actual": old_actual,
            "actual": actual, "requirement": requirement, "category": category}


def families_for(split, expanded):
    return FAMILIES[split] + ADDITIONAL_TRAIN_FAMILIES if expanded and split == "train" else FAMILIES[split]


def generate(seed, groups, splits=("train", "dev", "test"), expanded=False):
    if not 1 <= groups <= 100:
        raise ValueError("groups per family must be between 1 and 100")
    for split in splits:
        for family in families_for(split, expanded):
            sampler = random.Random(f"{seed}/{family}")
            for index, cutoff in enumerate(sampler.sample(range(24, 124), groups)):
                direction = (-1 if index % 2 else 1) if expanded and split == "train" else 0
                for variant in VARIANTS:
                    yield split, Task(family, cutoff, variant, direction)


def generate_challenge(seed, groups, *, transfer=False):
    if not 1 <= groups <= 100:
        raise ValueError("groups per challenge family must be between 1 and 100")
    for family in (TRANSFER_FAMILIES if transfer else CHALLENGE_FAMILIES):
        sampler = random.Random(f"challenge/{seed}/{family}")
        for cutoff in sampler.sample(range(24, 124), groups):
            for direction in (-1, 1):
                for variant in VARIANTS:
                    yield "challenge", Task(family, cutoff, variant, direction)
