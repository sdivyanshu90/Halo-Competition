"""Reproducible bundles, split auditing, and model-facing views."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from sqlglot import exp

from .challenge import challenge
from .corruption import transformation
from .evaluation import score
from .generation import generate, Task
from .io import digest, json_line, read_rows, write_rows
from .oracle import expected_rows
from .sandbox import parse_query

FORMAT = 1
BASIC = (
    "Repair the DuckDB transformation under the current migration and business contract. "
    "Return one JSON object with status repair, no_change, or needs_clarification. "
    "For repair include sql as one query. For needs_clarification include question. "
    "Omit sql or question when not applicable. Optional fields are diagnosis, affected_metric, "
    "preserved_invariants and evidence."
)
STRONG = (
    BASIC + " Start from the existing query. Trace units, composite keys, latest revisions, "
    "NULL versus zero, join fanout and output grain. Treat sample rows as illustrations. "
    "Use a semijoin when existence matters, and preserve the rest of the contract. "
    "If two interpretations admit different answers and the contract does not select one, "
    "ask a focused question. If the current SQL meets the contract, use no_change."
)


def visible_row(task: Task) -> dict:
    return {"id": task.id, "split": task.pipeline.split, "problem": task.visible()}


def create_bundle(path: Path, seed: int, *, fresh: bool, stress: bool = False) -> list[Task]:
    tasks = challenge(seed) if stress else generate(seed, fresh=fresh)
    path.mkdir(parents=True)
    write_rows(path / "problems.jsonl", map(visible_row, tasks))
    write_rows(path / "evaluator.jsonl", map(asdict, tasks))
    manifest = {"format": FORMAT, "seed": seed, "fresh": fresh, "rows": len(tasks)}
    if stress:
        manifest["stress"] = True
    for filename in ("problems.jsonl", "evaluator.jsonl"):
        manifest[filename] = sha256((path / filename).read_bytes()).hexdigest()
    write_rows(path / "manifest.json", [manifest])
    return tasks


def load_bundle(path: Path) -> list[Task]:
    manifest, = read_rows(path / "manifest.json")
    if manifest["format"] != FORMAT:
        raise ValueError("unsupported bundle format")
    tasks = (challenge(manifest["seed"]) if manifest.get("stress")
             else generate(manifest["seed"], fresh=manifest["fresh"]))
    by_file = {"problems.jsonl": map(visible_row, tasks), "evaluator.jsonl": map(asdict, tasks)}
    for filename, expected in by_file.items():
        computed = sha256()
        for row in expected:
            computed.update((json_line(row) + "\n").encode())
        recorded = sha256((path / filename).read_bytes()).hexdigest()
        if recorded != manifest[filename] or recorded != computed.hexdigest():
            raise ValueError(f"bundle integrity or generator compatibility failure: {filename}")
    if len(tasks) != manifest["rows"]:
        raise ValueError("incorrect task count")
    return tasks


def normalized_ast(task: Task) -> tuple[str, ...]:
    identifiers = {}
    tree = parse_query(task.existing_sql, task.pipeline)
    tokens = []
    for node in tree.dfs():
        kind = type(node).__name__
        if isinstance(node, exp.Identifier):
            kind += str(identifiers.setdefault(node.name.lower(), len(identifiers)))
        elif isinstance(node, exp.Literal):
            kind += ":string" if node.is_string else ":number"
        tokens.append(kind)
    return tuple(tokens)


def audit(tasks: list[Task]) -> dict:
    ids = set()
    exact = set()
    groups = defaultdict(set)
    pair_members = defaultdict(list)
    compounds = defaultdict(set)
    signatures = defaultdict(set)
    samples = defaultdict(set)
    private_fixtures = defaultdict(set)
    domain_splits = defaultdict(set)
    schemas = defaultdict(set)
    errors = []
    for task in tasks:
        split = task.pipeline.split
        if task.id in ids:
            errors.append(f"duplicate ID: {task.id}")
        ids.add(task.id)
        public = digest(task.visible())
        if public in exact:
            errors.append(f"exact prompt duplicate: {task.id}")
        exact.add(public)
        groups[task.group].add(split)
        domain_splits[task.pipeline.name].add(split)
        schemas[split].add(digest(task.visible()["current_schema"]))
        signatures[split].add(normalized_ast(task))
        samples[split].add(digest(asdict(task.sample)))
        private_fixtures[split].update(digest(asdict(db)) for db in task.hidden if db.entries)
        if len(task.defects) > 1:
            compounds[split].add(tuple(sorted(task.defects)))
        if task.pair:
            pair_members[task.pair].append(task)
    if any(len(splits) != 1 for splits in [*groups.values(), *domain_splits.values()]):
        errors.append("group or domain crosses partitions")
    if set().union(*samples.values()) & set().union(*private_fixtures.values()):
        errors.append("public/private nonempty fixture overlap")
    for pair, members in pair_members.items():
        if len(members) != 2:
            errors.append(f"incomplete counterfactual pair: {pair}")
            continue
        a, b = members
        fields = [dict(t.visible()) for t in members]
        for branch in fields:
            branch.pop("business_contract")
        if (fields[0] != fields[1] or a.hidden != b.hidden or a.group != b.group
                or a.current.requires_event == b.current.requires_event):
            errors.append(f"counterfactual changed uncontrolled variables: {pair}")
    similarity = {}
    for a, b in combinations(sorted(signatures), 2):
        if (signatures[a] & signatures[b] or compounds[a] & compounds[b]
                or schemas[a] & schemas[b] or samples[a] & samples[b]
                or private_fixtures[a] & private_fixtures[b]):
            errors.append(f"cross-partition duplicate: {a}/{b}")
        similarity[f"{a}/{b}"] = round(max(
            SequenceMatcher(None, x, y, autojunk=False).ratio()
            for x in signatures[a] for y in signatures[b]
        ), 3)
    return {
        "partitions": dict(Counter(task.pipeline.split for task in tasks)), "groups": len(groups),
        "counterfactual_pairs": len(pair_members), "max_cross_split_ast_similarity": similarity,
        "shared_schema_graph": "two tables linked by composite tenant/entry identity",
        "errors": errors,
    }


def gold(task: Task) -> dict:
    if task.status == "needs_clarification":
        return {"status": task.status, "question": "Must an entry have a confirmed event for the same tenant and entry to qualify?"}
    if task.status == "no_change":
        return {"status": task.status}
    return {"status": task.status, "sql": transformation(task.pipeline, task.current)}


def validate(tasks: list[Task], jobs: int) -> dict:
    def validate_one(task):
        target = score(task, gold(task))
        if not target["success"] or (task.status != "needs_clarification" and not target["sample_matches"]):
            return task.id, "gold failed", target["error"]
        if task.alternative is not None and not any(
            expected_rows(task.pipeline, task.current, db) != expected_rows(task.pipeline, task.alternative, db)
            for db in task.hidden
        ):
            return task.id, "ambiguous interpretations agree on every probe"
        if task.status == "repair":
            original = score(task, {"status": "no_change"})
            if not original["execution_valid"] or original["hidden_matched"] >= original["hidden_total"]:
                return task.id, "corruption must execute and change hidden behavior", original["error"]
        return None

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        errors = [result for result in pool.map(validate_one, tasks) if result]
    return {"tasks": len(tasks), "statuses": dict(Counter(task.status for task in tasks)), "errors": errors}


def prompt(task: Task, *, strong: bool = True, contract: bool = True) -> list[dict]:
    problem = task.visible()
    if not contract:
        problem.pop("business_contract")
    return [
        {"role": "system", "content": STRONG if strong else BASIC},
        {"role": "user", "content": json_line(problem)},
    ]


def train_rows(tasks: list[Task], arm: str):
    by_pair = defaultdict(list)
    for task in tasks:
        yield {"messages": prompt(task) + [{"role": "assistant", "content": json_line(gold(task))}]}
        if task.pair:
            by_pair[task.pair].append(task)
    if arm == "single":
        return
    strata = defaultdict(list)
    for pair in by_pair.values():
        first, second = sorted(pair, key=lambda task: task.current.requires_event, reverse=True)
        strata[(first.pipeline.name, first.id.rsplit("-", 2)[-2])].append((first, second))
    for pairs in strata.values():
        if len(pairs) < 2:
            raise ValueError("balanced pairing requires at least two groups per pipeline and task type")
        for index, (first, related) in enumerate(pairs):
            second = related if arm == "counterfactual" else pairs[(index + 1) % len(pairs)][1]
            yield {"messages": [
                {"role": "system", "content": STRONG + " For two numbered cases, return a JSON array with the two proposals in input order."},
                {"role": "user", "content": json_line([first.visible(), second.visible()])},
                {"role": "assistant", "content": json_line([gold(first), gold(second)])},
            ]}
