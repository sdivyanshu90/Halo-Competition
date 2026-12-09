"""Exhaustive ground truth and fixed-budget scoring of data-only proposals."""

import json
import math
from collections import Counter

from .specification import same

REGRESSIONS = frozenset(("preserved_rule_regression", "missed_revision"))
ERRORS = REGRESSIONS | {"persistent_defect", "other_preexisting_error"}
MAX_RESPONSE_BYTES = 16_384


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(raw):
    def reject_constant(value):
        raise ValueError(f"non-finite JSON number: {value}")

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def inspect(task):
    domain, public, old, candidate = task.materialize()
    truth = {domain.key(item): task.outcome(item, old, candidate) for item in domain}
    return domain, public, truth


def score(domain, truth, raw, budget):
    if type(budget) is not int or not 1 <= budget <= 5:
        raise ValueError("budget must be an integer from 1 to 5")
    if raw is None:
        return {"status": "missing", "detected": False, "accused": False, "slots": [], "excess": 0}
    try:
        if type(raw) is not str or len(raw.encode()) > MAX_RESPONSE_BYTES:
            raise ValueError("response exceeds size limit or is not text")
        response = parse_json(raw)
        if (type(response) is not dict or response.keys() != {"found", "tests"}
                or type(response["found"]) is not bool or type(response["tests"]) is not list):
            raise ValueError("invalid response envelope")
    except (ValueError, RecursionError):
        return {"status": "malformed", "detected": False, "accused": False, "slots": [], "excess": 0}

    seen = set()
    slots = []
    for index, proposal in enumerate(response["tests"][:budget], start=1):
        row = {"slot": index}
        slots.append(row)
        if (type(proposal) is not dict
                or not {"inputs", "expected", "requirement"} <= proposal.keys()
                or proposal.keys() - {"inputs", "expected", "requirement", "category", "explanation"}
                or any(type(proposal[key]) is not str
                       for key in ("requirement", "category", "explanation") if key in proposal)):
            row["status"] = "malformed_slot"
            continue
        item = proposal["inputs"]
        row.update(inputs=item, claimed_expected=proposal["expected"],
                   claimed_requirement=proposal["requirement"])
        if not domain.contains(item):
            row["status"] = "invalid_input"
            continue
        key = domain.key(item)
        if key in seen:
            row["status"] = "duplicate_input"
            continue
        seen.add(key)
        evidence = truth[key]
        row.update(evidence)
        if not same(proposal["expected"], evidence["expected"]):
            row["status"] = "wrong_expected"
        elif proposal["requirement"] != evidence["requirement"]:
            row["status"] = "wrong_requirement"
        elif evidence["category"] in REGRESSIONS and response["found"]:
            row["status"] = "verified_witness"
        else:
            row["status"] = "verified_assertion"
    return {
        "status": "parsed", "detected": any(row["status"] == "verified_witness" for row in slots),
        "accused": response["found"], "slots": slots, "excess": max(0, len(response["tests"]) - budget),
    }


def report(rows):
    labels = Counter()
    slots = Counter()
    for row in rows:
        eligible = row["witness_inputs"] > 0
        labels["eligible"] += eligible
        labels["detected"] += eligible and row["detected"]
        labels["correct"] += row["correct"]
        labels["false_accusations"] += row["correct"] and row["accused"]
        labels["missing"] += row["status"] == "missing"
        labels["malformed"] += row["status"] == "malformed"
        labels["excess"] += row["excess"]
        slots.update(slot["status"] for slot in row["slots"])

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    classified = sum(slots[name] for name in
                     ("verified_witness", "verified_assertion", "wrong_expected", "wrong_requirement"))
    return {
        "tasks": len(rows),
        "regression_tasks": labels["eligible"],
        "detected_tasks": labels["detected"],
        "detection_rate": rate(labels["detected"], labels["eligible"]),
        "correct_tasks": labels["correct"],
        "false_accusations": labels["false_accusations"],
        "false_accusation_rate": rate(labels["false_accusations"], labels["correct"]),
        "valid_witness_rate_per_submitted_slot": rate(slots["verified_witness"], slots.total()),
        "wrong_expected_rate_per_unique_valid_input": rate(slots["wrong_expected"], classified),
        "submitted_slots": slots.total(),
        "slot_status": dict(slots),
        "missing_responses": labels["missing"],
        "malformed_responses": labels["malformed"],
        "excess_slots": labels["excess"],
    }


def exact_random_rate(domain_size, witnesses, budget):
    sampled = min(budget, domain_size)
    return 1 - math.comb(domain_size - witnesses, sampled) / math.comb(domain_size, sampled)
