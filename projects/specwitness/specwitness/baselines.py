"""Input selectors followed by explicitly privileged oracle-backed assertions."""

import json
import random
import re
from collections import Counter, deque

from .evaluation import REGRESSIONS


def boundary_priority(domain, public, item):
    visible = " ".join((public["candidate_code"], *public["revised_spec"].values()))
    literals = Counter(int(number) for number in re.findall(r"\b\d+\b", visible))
    distances = []
    for field in domain.fields:
        value = item[field.name]
        if type(value) is int:
            landmarks = {min(field.values): 0, max(field.values): 0, **literals}
            distances.append(min((abs(value - n), -count) for n, count in landmarks.items()))
    return min(distances, default=(0, 0)), sum(distance for distance, _ in distances)


def stratified_order(domain, inputs):
    """Exercise each observed exception/state combination before resampling it."""
    categories = [field.name for field in domain.fields if type(field.values[0]) is not int]
    strata = {}
    for item in inputs:
        key = tuple(item[name] for name in categories)
        strata.setdefault(key, deque()).append(item)
    while strata:
        for key in list(strata):
            values = strata[key]
            yield values.popleft()
            if not values:
                del strata[key]


def propose(method, task_id, domain, public, truth, budget, seed):
    inputs = list(domain)
    rng = random.Random(f"{seed}/{task_id}")
    rng.shuffle(inputs)
    if method == "boundary":
        inputs.sort(key=lambda item: boundary_priority(domain, public, item))
    elif method == "stratified":
        inputs = list(stratified_order(domain, inputs))
    elif method == "exhaustive":
        inputs.sort(key=lambda item: truth[domain.key(item)]["category"] not in REGRESSIONS)
    tests = []
    found = False
    for item in inputs[:budget]:
        result = truth[domain.key(item)]
        found |= result["category"] in REGRESSIONS
        tests.append({"inputs": item, "expected": result["expected"],
                      "requirement": result["requirement"]})
    return json.dumps({"found": found, "tests": tests})
