from collections import Counter, defaultdict
from difflib import SequenceMatcher
from time import monotonic

from .generation import Task
from .oracle import expected_rows, invariants
from .sandbox import parse_query, QueryError, run_sql

from .proposal import parse_proposal

INTEGER_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
                 "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT"}


def check_output(task: Task, database, actual: dict) -> dict:
    if "error" in actual:
        return {"matches": False, "execution_valid": False, "invariant_failures": [], "error": actual["error"]}
    keys = task.pipeline.columns
    column_types = actual["types"]
    schema_ok = tuple(actual["columns"]) == keys and all(
        kind == "VARCHAR" if name == "segment" else kind in INTEGER_TYPES
        for name, kind in zip(keys, column_types, strict=True)
    )
    if not schema_ok:
        return {"matches": False, "execution_valid": True, "invariant_failures": ["output schema"]}
    rows = [tuple(row) for row in actual["rows"]]
    if any(
        not (value is None and name == "total_cents")
        and type(value) is not (str if name == "segment" else int)
        for row in rows for name, value in zip(keys, row, strict=True)
    ):
        return {"matches": False, "execution_valid": True, "invariant_failures": ["output value types"]}
    failures = invariants(task.pipeline, rows, database)
    expected = expected_rows(task.pipeline, task.current, database)
    return {
        "matches": Counter(rows) == Counter(expected) and not failures,
        "execution_valid": True,
        "invariant_failures": failures,
    }


def clarification_targets_eligibility(question: str) -> bool:
    words = question.casefold()
    return ("event" in words and any(word in words for word in ("requir", "must", "includ", "only", "without")))


def ast_edit_size(task: Task, sql: str) -> int:
    def tokens(source):
        return [type(node).__name__ + (":" + str(node.this) if node.is_leaf() else "")
                for node in parse_query(source, task.pipeline).dfs()]

    return sum(max(i2-i1, j2-j1) for tag, i1, i2, j1, j2 in
               SequenceMatcher(None, tokens(task.existing_sql), tokens(sql), autojunk=False).get_opcodes()
               if tag != "equal")


def score(task: Task, value: object) -> dict:
    started = monotonic()
    verdict = {
        "id": task.id, "group": task.group, "pair": task.pair, "expected_status": task.status,
        "proposed_status": None, "success": False, "execution_valid": False,
        "sample_matches": False, "hidden_matched": 0, "hidden_total": len(task.hidden),
        "invariant_failures": [], "ast_edits": None, "defects": task.defects,
        "domain": task.pipeline.name, "error": None,
    }
    try:
        try:
            response = parse_proposal(value)
            verdict["proposed_status"] = response.status
            if response.status == "needs_clarification":
                verdict["success"] = (
                    task.alternative is not None and clarification_targets_eligibility(response.question)
                )
                return verdict
            sql = task.existing_sql if response.status == "no_change" else response.sql
            databases = [task.sample, *task.hidden]
            outputs = run_sql(task.pipeline, sql, databases)
            checks = [check_output(task, database, output)
                      for database, output in zip(databases, outputs, strict=True)]
            verdict.update(
                execution_valid=all(check["execution_valid"] for check in checks),
                sample_matches=checks[0]["matches"],
                hidden_matched=sum(check["matches"] for check in checks[1:]),
                invariant_failures=sorted({failure for check in checks for failure in check["invariant_failures"]}),
                error=next((check["error"] for check in checks if "error" in check), None),
                success=response.status == task.status and all(check["matches"] for check in checks[1:]),
            )
            if response.status == "repair" and verdict["execution_valid"]:
                verdict["ast_edits"] = ast_edit_size(task, sql)
        except (QueryError, ValueError) as error:
            verdict["error"] = str(error)
        return verdict
    finally:
        verdict["seconds"] = round(monotonic() - started, 6)


def summarize(rows: list[dict]) -> dict:
    repair = [row for row in rows if row["expected_status"] == "repair"]
    clean = [row for row in rows if row["expected_status"] == "no_change"]
    ambiguous = [row for row in rows if row["expected_status"] == "needs_clarification"]
    proposals = [row for row in rows if row["proposed_status"] == "repair"]
    pairs = defaultdict(list)
    for row in rows:
        if row["pair"]:
            pairs[row["pair"]].append(row["success"])

    def ratio(successes, denominator):
        return {"successes": successes, "total": denominator,
                "rate": successes / denominator if denominator else None}

    return {
        "semantic_repair_success": ratio(sum(row["success"] for row in repair), len(repair)),
        "overall_success": ratio(sum(row["success"] for row in rows), len(rows)),
        "repair_precision": ratio(sum(row["success"] for row in proposals), len(proposals)),
        "corruption_detection_recall": ratio(sum(row["proposed_status"] == "repair" for row in repair), len(repair)),
        "corruption_detection_precision": ratio(sum(row["expected_status"] == "repair" for row in proposals), len(proposals)),
        "false_modification": ratio(sum(row["proposed_status"] == "repair" for row in clean), len(clean)),
        "clarification_success": ratio(sum(row["success"] for row in ambiguous), len(ambiguous)),
        "repair_execution_valid": ratio(sum(row["execution_valid"] for row in proposals), len(proposals)),
        "repair_invariant_pass": ratio(sum(row["execution_valid"] and not row["invariant_failures"] for row in proposals), len(proposals)),
        "hidden_database_matches_on_repairs": ratio(sum(row["hidden_matched"] for row in repair),
                                                     sum(row["hidden_total"] for row in repair)),
        "counterfactual_pair_success": ratio(sum(len(pair) == 2 and all(pair) for pair in pairs.values()), len(pairs)),
        "repair_by_corruption": {
            name: ratio(sum(row["success"] for row in repair if name in row["defects"]),
                        sum(name in row["defects"] for row in repair))
            for name in sorted({name for row in repair for name in row["defects"]})
        },
        "compound_repair_success": ratio(sum(row["success"] and len(row["defects"]) > 1 for row in repair),
                                         sum(len(row["defects"]) > 1 for row in repair)),
        "evaluator_seconds": round(sum(row["seconds"] for row in rows), 3),
    }
