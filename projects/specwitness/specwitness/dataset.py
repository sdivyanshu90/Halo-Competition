"""Reproducible pilot bundles and split audit."""

import json
import random
from collections import Counter, defaultdict

from .evaluation import ERRORS, REGRESSIONS, inspect, parse_json, score
from .generation import CHALLENGE_FAMILIES, FAMILIES, TRANSFER_FAMILIES, VARIANTS, Task, digest, families_for
from .specification import same

SCHEMA = 1
PROMPT = (
    "Find counterexamples to the revised specification within the supplied input domain. "
    "Return one JSON object with exactly the keys found (boolean) and tests (array). "
    "Each test must contain inputs (object), expected (the revised result), and requirement "
    "(the applicable revised rule identifier). You may add a category or explanation string "
    "to a test. Set found to true only for revised-spec violations. Return an empty tests "
    "array when you have no witness."
)
STRONG_PROMPT = (
    "Compare the old and revised rules before comparing implementations. Work out which behavior "
    "should change and which exceptions must be preserved. Consider inclusive boundaries, overlapping "
    "conditions, and combinations of input fields. Mentally evaluate the revised rule and the candidate "
    "for each proposed input. Submit only inputs that distinguish those results."
)
WORKED_EXAMPLE = (
    "First derive expected from the revised prose. Separately execute the candidate at the same input. "
    "Only keep the input if those outputs differ. Put tests before found in the JSON response. "
    "For example, a revised rule for tile orders says a waived order always returns waived, "
    "and an unwaived order returns bulk when boxes * 3 + loose is at least 17, or regular otherwise. "
    "If the candidate uses > 17 and preserves waivers, boxes=5, loose=2, waived=false gives "
    "bulk under the rule and regular in the candidate. The answer is "
    '{"tests":[{"inputs":{"boxes":5,"loose":2,"waived":false},"expected":"bulk","requirement":"bulk_limit"}],'
    '"found":true}. If the candidate instead uses >= 17 and preserves waivers, those outputs agree '
    'and the correct response is {"tests":[],"found":false}. Apply this reasoning to the actual task.'
)


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [parse_json(line) for line in stream]


def write_bundle(path, pairs, seed):
    public, private = [], []
    for split, task in pairs:
        _, task_data, _, _ = task.materialize()
        public.append({"id": task.id, "problem": task_data})
        private.append({"split": split, **task.private()})
    if not public:
        raise ValueError("cannot write an empty bundle")
    path.mkdir(parents=True, exist_ok=False)
    write_jsonl(path / "problems.jsonl", public)
    write_jsonl(path / "evaluator.jsonl", private)
    manifest = {"schema": SCHEMA, "seed": seed, "tasks": len(public),
                "problem_digest": digest(public), "evaluator_digest": digest(private)}
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_bundle(path):
    manifest = parse_json((path / "manifest.json").read_text(encoding="utf-8"))
    public = read_jsonl(path / "problems.jsonl")
    private = read_jsonl(path / "evaluator.jsonl")
    if (manifest["schema"] != SCHEMA or manifest["tasks"] != len(public)
            or len(public) != len(private) or not public
            or digest(public) != manifest["problem_digest"]
            or digest(private) != manifest["evaluator_digest"]):
        raise ValueError("bundle does not match its manifest")

    ids = set()
    for row, fixture in zip(public, private, strict=True):
        task = Task(fixture["family"], fixture["cutoff"], fixture["variant"], fixture.get("direction", 0))
        split = fixture["split"]
        if split == "challenge":
            allowed_families, allowed_directions = CHALLENGE_FAMILIES + TRANSFER_FAMILIES, {-1, 1}
        elif split == "fresh":
            allowed_families, allowed_directions = FAMILIES["test"], {0}
        elif split in FAMILIES:
            allowed_families = families_for(split, bool(task.direction))
            allowed_directions = {-1, 0, 1} if split == "train" else {0}
        else:
            raise ValueError("invalid split")
        if (task.id != row["id"] or task.id != fixture["id"] or task.id in ids
                or type(task.direction) is not int or task.direction not in allowed_directions
                or task.family not in allowed_families or task.variant not in VARIANTS):
            raise ValueError("invalid task identity or split")
        ids.add(task.id)
        yield split, task, row["problem"]


def validate(records):
    totals = Counter()
    groups = defaultdict(dict)
    for split, task, public in records:
        domain, reconstructed, truth = inspect(task)
        if public != reconstructed:
            raise ValueError(f"public inputs differ from evaluator fixture for {task.id}")
        errors = sum(value["category"] in ERRORS for value in truth.values())
        if bool(errors) == (task.variant in {"correct", "correct_refactor"}):
            raise ValueError(f"wrong candidate classification for {task.id}")
        if any(not same(value["old_expected"], value["old_actual"]) for value in truth.values()):
            raise ValueError(f"original candidate mismatch for {task.id}")
        if not any(not same(value["old_expected"], value["expected"]) for value in truth.values()):
            raise ValueError(f"no specification change for {task.id}")
        totals[split] += len(truth)
        groups[(split, task.group, task.direction)][task.variant] = (
            public, [value["actual"] for value in truth.values()]
        )

    for variants in groups.values():
        if set(variants) != set(VARIANTS):
            raise ValueError("incomplete contrast/refactor group")
        correct = variants["correct"][0]
        contrast = variants["counterfactual"][0]
        if {key for key in correct if correct[key] != contrast[key]} != {"revised_spec"}:
            raise ValueError("counterfactual must change only the revised specification")
        for original, rewritten in (("correct", "correct_refactor"), ("operator", "faulty_refactor")):
            if (variants[original][0]["candidate_code"] == variants[rewritten][0]["candidate_code"]
                    or variants[original][1] != variants[rewritten][1]):
                raise ValueError("invalid behavior-preserving refactor")
    for (split, group, direction), variants in groups.items():
        if split != "challenge":
            continue
        mirrored = groups.get((split, group, -direction))
        if not mirrored:
            raise ValueError("missing mirrored challenge group")
        correct, counterfactual = variants["correct"][0], mirrored["counterfactual"][0]
        if {key for key in correct if correct[key] != counterfactual[key]} != {"candidate_code"}:
            raise ValueError("mirrored challenges must balance revised specification labels")
    return {"groups": len({(split, group) for split, group, _ in groups}),
            "exhaustive_inputs_by_split": dict(totals)}


def audit(records):
    lookups = defaultdict(lambda: defaultdict(set))
    prompt_ids = defaultdict(list)
    for split, task, public in records:
        domain, _, _, candidate = task.materialize()
        prompt_ids[digest(public)].append(task.id)
        lookups["group"][task.group].add(split)
        lookups["family"][task.family].add(split)
        lookups["specification"][digest([public["old_spec"], public["revised_spec"]])].add(split)
        lookups["ast"][digest(candidate.signature())].add(split)
        lookups["abstract_ast"][digest(candidate.signature(abstract_constants=True))].add(split)
        behavior = [candidate(item) for item in domain]
        lookups["behavior"][digest([public["valid_inputs"], behavior])].add(split)
    duplicates = [matches for matches in prompt_ids.values() if len(matches) > 1]
    overlaps = {kind: [key for key, splits in values.items() if len(splits) > 1]
                for kind, values in lookups.items()}
    required = ("group", "family", "specification")
    return {"passed": not duplicates and all(not overlaps[key] for key in required),
            "exact_duplicate_prompts": duplicates,
            "cross_split_collisions": {key: len(values) for key, values in overlaps.items()}}


def model_prompt(public, budget, strong=False, omit_specs=False, worked=False):
    problem = {**public, "max_tests": budget}
    if omit_specs:
        problem["requirement_ids"] = sorted(problem["revised_spec"])
        del problem["old_spec"]
        del problem["revised_spec"]
    prompt = f"{PROMPT} {STRONG_PROMPT}" if strong else PROMPT
    if worked:
        prompt = f"{prompt} {WORKED_EXAMPLE}"
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(problem, sort_keys=True)}]


def training_rows(records, split, budget, pairing="none", seed=73):
    """Provide identical singleton supervision and controlled auxiliary pairs."""
    by_family = defaultdict(lambda: defaultdict(dict))
    teaching = False
    for partition, task, public in records:
        if partition != split:
            continue
        domain, _, truth = inspect(task)
        teaching = bool(task.direction)
        if teaching:
            pools = defaultdict(list)
            for item in domain:
                value = truth[domain.key(item)]
                if value["category"] in REGRESSIONS:
                    pools[value["category"], value["requirement"]].append((item, value))
            rng = random.Random(f"target/{seed}/{task.id}")
            witnesses = []
            for items in pools.values():
                item, value = rng.choice(items)
                expected, actual = json.dumps(value["expected"]), json.dumps(value["actual"])
                witnesses.append({
                    "inputs": item, "expected": value["expected"], "requirement": value["requirement"],
                    "explanation": f"The revised rule returns {expected}. The candidate returns {actual}.",
                })
            tests = witnesses[:budget]
            result = {"tests": tests, "found": bool(tests)}
            verified = score(domain, truth, json.dumps(result), budget)
            if bool(pools) != verified["detected"] or any(
                slot["status"] != "verified_witness" for slot in verified["slots"]
            ):
                raise ValueError(f"invalid supervised witness for {task.id}")
            yield {"messages": [*model_prompt(public, budget, strong=True), assistant(result, ordered=True)]}
            if task.variant in ("correct", "counterfactual"):
                by_family[task.family][task.group][task.variant] = public, result
            continue
        witnesses = []
        requirements = set()
        for item in domain:
            value = truth[domain.key(item)]
            rule = value["requirement"]
            if value["category"] in REGRESSIONS and rule not in requirements:
                witnesses.append({"inputs": item, "expected": value["expected"], "requirement": rule})
                requirements.add(rule)
        tests = witnesses[:budget]
        result = {"found": bool(tests), "tests": tests}
        yield {"messages": [*model_prompt(public, budget), assistant(result)]}
        if task.variant in ("correct", "counterfactual"):
            by_family[task.family][task.group][task.variant] = public, result

    if pairing == "none":
        return
    pair_prompt = (
        "The user supplies two problems. Solve each independently within the shared max_tests budget "
        "per problem. Return a JSON object with only an answers array in input order. Each answer "
        "must be an object with found (boolean) and tests (array). Each test must contain inputs "
        "(object), expected (the revised result), and requirement (the applicable revised rule identifier). "
        "Set found to true only if you have a counterexample to that problem's revised specification."
    )
    if teaching:
        pair_prompt += " In each answer, put tests before found and explain the expected and candidate outputs separately."
    rng = random.Random(seed)
    for groups in by_family.values():
        members = list(groups.values())
        if len(members) < 2:
            raise ValueError("pairing requires at least two groups per family")
        rng.shuffle(members)
        pairs = []
        for index, group in enumerate(members):
            partner = group if pairing == "counterfactual" else members[(index + 1) % len(members)]
            pairs.append([group["correct"], partner["counterfactual"]])
        if teaching:
            for first, second in zip(members[::2], members[1::2], strict=False):
                for label in ("correct", "counterfactual"):
                    pairs.append([first[label], second[label]])
        for pair in pairs:
            if rng.choice((False, True)):
                pair.reverse()
            problems, answers = zip(*pair, strict=True)
            yield {"messages": [
                {"role": "system", "content": pair_prompt},
                {"role": "user", "content": json.dumps(
                    {"problems": problems, "max_tests": budget}, sort_keys=True
                )},
                assistant({"answers": answers}, ordered=teaching),
            ]}


def assistant(answer, ordered=False):
    return {"role": "assistant", "content": json.dumps(answer, sort_keys=not ordered)}


def training_execution_probes(records, split, budget, seed=73):
    """Teach the same candidate-input execution under both versions of its specification."""
    if split != "train":
        raise ValueError("execution probes are reserved for training groups")
    yield from training_rows(records, split, budget, seed=seed)
    groups = defaultdict(dict)
    for partition, task, _ in records:
        if partition == split and task.direction and task.variant in ("correct", "counterfactual"):
            groups[task.group][task.variant] = task
    if not groups:
        raise ValueError("execution probes require expanded training groups")
    instruction = (
        "For probe_input, compute expected from revised_spec and actual by executing candidate_code "
        "at the same input. Return one JSON object with exactly expected, actual, requirement, "
        "and violation. Preserve each output's type. Set violation to true only when expected "
        "and actual differ."
    )
    rng = random.Random(seed)
    for members in groups.values():
        if set(members) != {"correct", "counterfactual"}:
            raise ValueError("incomplete execution-probe group")
        positive = members["counterfactual"]
        negative = members["correct"]
        domain, positive_public, positive_truth = inspect(positive)
        _, negative_public, negative_truth = inspect(negative)
        if positive_public["candidate_code"] != negative_public["candidate_code"]:
            raise ValueError("probe pair must share candidate code")
        cases = [item for item in domain if positive_truth[domain.key(item)]["category"] in REGRESSIONS]
        if not cases:
            raise ValueError("probe pair has no counterfactual witness")
        item = rng.choice(cases)
        key = domain.key(item)
        wrong, correct = positive_truth[key], negative_truth[key]
        if not same(correct["expected"], correct["actual"]) or not same(wrong["actual"], correct["actual"]):
            raise ValueError("probe pair does not verify the same candidate output under opposite labels")
        for public, result in ((positive_public, wrong), (negative_public, correct)):
            yield {"messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps({**public, "probe_input": item}, sort_keys=True)},
                assistant({"expected": result["expected"], "actual": result["actual"],
                           "requirement": result["requirement"],
                           "violation": not same(result["expected"], result["actual"])}, ordered=True),
            ]}
