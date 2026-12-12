"""Public-only boundary probes and compact revised-spec assertion verification."""

import ast
import itertools
import json
import math
import random
import re

from .evaluation import REGRESSIONS, inspect, parse_json, score
from .generation import digest
from .specification import Domain, Field, Program, interpret, same

PROMPT = (
    'For each supplied input, apply the revised rules in order. Return only a JSON array '
    'with one pair [output, "rule_id"] per input, in input order. Use exactly the specified '
    'output type. Use null for a slot only if you cannot determine its result. '
    'Example for two inputs: [["ready","minimum"],["hold","exception"]]. No explanation.'
)
FEATURE_PROMPT = (
    "Return only a JSON array of exactly three pairs [output, rule_id], one per input in the supplied order. "
    "Use the revised rules and the declared output type. Treat arithmetic facts as exact operands and "
    "comparisons to visible numbers. Determine the outcome independently at each input. "
    "Worked example: rule refund returns deferred if a refund is pending. Otherwise rule limit "
    "returns confirm if shipment weight plus packaging is at most 10, or split otherwise. "
    "For a normal shipment at total 11, a pending refund at total 9, and a normal shipment at total 10, "
    'the output is [["split","limit"],["deferred","refund"],["confirm","limit"]]. '
    "For the supplied inputs, use only rule IDs from the supplied revised_spec. Use null for an uncertain slot. "
    "No prose or code fences."
)
MAX_DOMAIN = 25_000


def public_domain(problem):
    fields = []
    for field in problem["valid_inputs"]:
        if field["type"] == "integer":
            size = field["max"] - field["min"] + 1
            if not 1 <= size <= MAX_DOMAIN:
                raise ValueError("invalid field range")
            values = tuple(range(field["min"], field["max"] + 1))
        else:
            values = tuple(field["choices"])
        fields.append(Field(field["name"], values))
    if not fields or not 1 <= math.prod(len(field.values) for field in fields) <= MAX_DOMAIN:
        raise ValueError("declared input domain exceeds the probe scan limit")
    return Domain(tuple(fields))


def code_comparisons(program):
    comparisons = []
    for node in ast.walk(program.expression):
        if not isinstance(node, ast.Compare):
            continue
        left, right = node.left, node.comparators[0]
        left_fields = any(isinstance(child, ast.Name) for child in ast.walk(left))
        right_fields = any(isinstance(child, ast.Name) for child in ast.walk(right))
        if left_fields == right_fields:
            continue
        expression, constant = (left, right) if left_fields else (right, left)
        value = interpret(constant, {})
        if type(value) is int:
            comparisons.append((expression, value))
    return comparisons


def numbers(rules):
    return {int(number) for rule in rules.values() for number in re.findall(r"\b\d+\b", rule)}


def shortlist(problem, budget, *, ensure_change=False):
    """Scan bounded public code and pick a revised boundary, opposite side and guard flip."""
    if not 1 <= budget <= 3:
        raise ValueError("one to three probes are supported")
    domain = public_domain(problem)
    fields = tuple(field.name for field in domain.fields)
    original = Program.parse(problem["original_code"], fields)
    candidate = Program.parse(problem["candidate_code"], fields)
    comparisons = code_comparisons(candidate) + code_comparisons(original)
    changed = numbers(problem["revised_spec"]) - numbers(problem["old_spec"])
    numeric = tuple(field.name for field in domain.fields if type(field.values[0]) is int)
    categorical = tuple(field.name for field in domain.fields if field.name not in numeric)
    records = []
    for index, item in enumerate(domain):
        gaps = []
        for expression, literal in comparisons:
            value = interpret(expression, item)
            if type(value) is not int:
                continue
            anchors = changed or {literal}
            for anchor in anchors:
                gaps.append((abs(value - anchor), abs(literal - anchor), value - anchor, abs(value - literal)))
        gap = min(gaps, default=(MAX_DOMAIN, MAX_DOMAIN, 0, MAX_DOMAIN))
        actual = candidate(item)
        old = original(item)
        records.append({
            "index": index, "inputs": item, "gap": gap, "differs": not same(old, actual),
            "category": tuple(item[key] for key in categorical),
            "numeric": tuple(item[key] for key in numeric),
        })

    def boundary(row):
        distance, nominal_gap, _, actual_gap = row["gap"]
        return distance, nominal_gap, not row["differs"], actual_gap, row["index"]

    first = min(records, key=boundary)
    chosen = [first]
    remaining = [row for row in records if row is not first]
    if budget > 1 and remaining:
        def opposite(row):
            crosses = (row["gap"][2] >= 0) != (first["gap"][2] >= 0)
            return row["category"] != first["category"], not crosses, *boundary(row)

        second = min(remaining, key=opposite)
        chosen.append(second)
        remaining.remove(second)
    if budget > 2 and remaining:
        def guard(row):
            return (row["numeric"] != first["numeric"], row["category"] == first["category"],
                    not row["differs"], *boundary(row))

        chosen.append(min(remaining, key=guard))
    # The first two slots stay fixed. Trade a redundant guard for a concrete
    # change only if every selected input produces identical public outputs.
    if ensure_change and len(chosen) == 3 and not any(row["differs"] for row in chosen):
        changed_rows = [row for row in records if row["differs"]]
        if changed_rows:
            chosen[2] = min(changed_rows, key=boundary)
    return [row["inputs"] for row in chosen], {"scanned_inputs": len(records),
                                              "public_program_calls": 2 * len(records)}


def arithmetic_facts(problem, inputs):
    """Expose only arithmetic relationships between public operands and numeric literals."""
    fields = tuple(field.name for field in public_domain(problem).fields)
    sources = (problem["candidate_code"], problem["original_code"])
    expressions = {}
    for source in sources:
        for expression, _ in code_comparisons(Program.parse(source, fields)):
            expressions.setdefault(ast.unparse(expression), expression)
    literals = sorted(numbers(problem["revised_spec"]) - numbers(problem["old_spec"]))
    if not literals:
        literals = sorted(numbers(problem["revised_spec"]))
    facts = []
    for item in inputs:
        row = []
        for label, expression in expressions.items():
            value = interpret(expression, item)
            if type(value) is int:
                row.append({
                    "expression": label, "value": value,
                    "relations": [[literal, "below" if value < literal else "above" if value > literal else "equal"]
                                  for literal in literals],
                })
        facts.append(row)
    return facts


def messages(problem, inputs, features=False):
    visible = {"output_type": problem["output_type"], "revised_spec": problem["revised_spec"], "inputs": inputs}
    instruction = PROMPT
    if features:
        visible["arithmetic_facts_in_input_order"] = arithmetic_facts(problem, inputs)
        instruction = FEATURE_PROMPT
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(visible, sort_keys=True)}]


def prepared_inputs(problem, features, *, ensure_change=False):
    inputs, cost = shortlist(problem, budget=3, ensure_change=ensure_change)
    if features:
        random.Random(digest(problem)).shuffle(inputs)
    return inputs, cost


def fit_and_prompts(records, split, features=False, *, ensure_change=False):
    for partition, task, problem in records:
        if partition != split:
            continue
        if split == "train" and ensure_change:
            raise ValueError("training rows use the original probe distribution")
        inputs, cost = prepared_inputs(problem, features, ensure_change=ensure_change)
        if split == "train":
            domain, _, truth = inspect(task)
            orders = [inputs]
            if features:
                # Use one boundary input and two alternatives to weaken fixed-position shortcuts.
                rng = random.Random(f"alternate/{digest(problem)}")
                remaining = [item for item in domain if item not in inputs]
                alternate = [inputs[rng.randrange(len(inputs))], *rng.sample(remaining, min(2, len(remaining)))]
                if len(alternate) < len(inputs):
                    alternate = inputs[1:] + inputs[:1]
                rng.shuffle(alternate)
                orders.append(alternate)
            for ordered in orders:
                targets = [[truth[domain.key(item)]["expected"], truth[domain.key(item)]["requirement"]]
                           for item in ordered]
                yield {"messages": [*messages(problem, ordered, features),
                                    {"role": "assistant", "content": json.dumps(targets)}]}
        else:
            yield {"id": task.id, "messages": messages(problem, inputs, features)}, {
                "id": task.id, "inputs": inputs, **cost,
            }


def score_assertions(domain, truth, problem, inputs, raw, budget=3):
    if raw is None:
        return score(domain, truth, None, budget), 0, 0, 0
    try:
        if len(raw.encode()) > 16_384:
            raise ValueError("oversized response")
        values = parse_json(raw)
        if type(values) is not list or len(values) != len(inputs):
            raise ValueError("expected one ordered slot per probe")
    except (ValueError, RecursionError):
        return score(domain, truth, "?", budget), 0, len(inputs), 0
    proposals = []
    assertions = []
    valid = invalid = abstained = 0
    out_type = int if problem["output_type"] == "integer" else str
    candidate = Program.parse(problem["candidate_code"], tuple(field.name for field in domain.fields))
    for item, value in itertools.islice(zip(inputs, values, strict=True), budget):
        if value is None:
            assertions.append({"inputs": item, "status": "abstained"})
            abstained += 1
            continue
        if (type(value) is not list or len(value) != 2 or type(value[0]) is not out_type
                or type(value[1]) is not str or value[1] not in problem["revised_spec"]):
            assertions.append({"inputs": item, "status": "invalid", "claim": value})
            invalid += 1
            continue
        expected, rule = value
        answer = truth[domain.key(item)]
        actual = candidate(item)
        correct_output = same(expected, answer["expected"])
        correct_rule = rule == answer["requirement"]
        valid += correct_output and correct_rule
        assertions.append({
            "inputs": item, "status": "exact" if correct_output and correct_rule else "wrong",
            "claimed_expected": expected, "expected": answer["expected"], "actual": actual,
            "claimed_requirement": rule, "requirement": answer["requirement"],
            "correct_output": correct_output, "correct_rule": correct_rule,
        })
        if not same(actual, expected):
            proposals.append({"inputs": item, "expected": expected, "requirement": rule})
    raw_proposals = json.dumps({"found": bool(proposals), "tests": proposals})
    result = score(domain, truth, raw_proposals, budget)
    result["probe_assertions"] = assertions
    return result, valid, invalid, abstained


def covered(domain, truth, inputs):
    return {truth[domain.key(item)]["category"] for item in inputs} & REGRESSIONS
