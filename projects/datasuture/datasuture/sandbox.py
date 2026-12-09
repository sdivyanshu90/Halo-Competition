"""Execute a capped SELECT subset over synthetic rows in a separate local process."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import sqlglot
from sqlglot import exp

from .specification import Database, Pipeline

MAX_QUERY_BYTES = 12_000
MAX_RESULT_ROWS = 512
MAX_DATABASES = 24
ALLOWED_NODES = frozenset("""
    Select From Table TableAlias Identifier Alias Column Star With CTE Subquery
    Join Where Group Having Order Ordered Limit Distinct Qualify Window Literal
    EQ NEQ GT GTE LT LTE And Or Not Is Null Boolean Exists In Between
    Add Sub Mul Div IntDiv Mod Neg Paren Cast TryCast DataType
    Sum Count Max Min Avg Abs Coalesce Case If RowNumber
""".split())


class QueryError(ValueError):
    pass


def parse_query(sql: str, pipeline: Pipeline) -> exp.Select:
    if type(sql) is not str or len(sql.encode("utf-8", errors="replace")) > MAX_QUERY_BYTES:
        raise QueryError("invalid query or query too large")
    try:
        statements = sqlglot.parse(sql, read="duckdb")
        if len(statements) != 1 or not isinstance(statements[0], exp.Select):
            raise QueryError("expected one SELECT")
        query = statements[0]
        ctes = {cte.alias_or_name.casefold() for cte in query.find_all(exp.CTE)}
        allowed_tables = {pipeline.facts, pipeline.events} | ctes
        for index, node in enumerate(query.walk()):
            if index >= 500:
                raise QueryError("query AST too large")
            if type(node).__name__ not in ALLOWED_NODES:
                raise QueryError(f"unsupported SQL expression: {type(node).__name__}")
            if isinstance(node, exp.With) and node.args.get("recursive"):
                raise QueryError("recursive queries are unsupported")
            if isinstance(node, exp.Table):
                if (not isinstance(node.this, exp.Identifier) or node.db or node.catalog
                        or node.name.casefold() not in allowed_tables):
                    raise QueryError("expected a synthetic source or CTE")
            if isinstance(node, exp.Join) and not node.args.get("on"):
                raise QueryError("joins require an ON predicate")
        return query
    except (sqlglot.errors.SqlglotError, RecursionError, ValueError) as error:
        raise QueryError(str(error)) from error


def run_sql(pipeline: Pipeline, sql: str, databases: list[Database]) -> list[dict]:
    parse_query(sql, pipeline)
    if not 1 <= len(databases) <= MAX_DATABASES:
        raise ValueError("invalid number of probe databases")
    request = {"pipeline": pipeline.name, "sql": sql,
               "databases": [[db.entries, db.events] for db in databases]}
    module_root = str(Path(__file__).resolve().parent.parent)
    with TemporaryDirectory(prefix="datasuture-") as scratch:
        try:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "datasuture._worker"],
                input=json.dumps(request), text=True, capture_output=True, timeout=12,
                cwd=scratch, env={"PATH": os.defpath, "PYTHONPATH": module_root,
                                  "OPENBLAS_NUM_THREADS": "1"},
            )
        except subprocess.TimeoutExpired as error:
            raise QueryError("SQL execution timed out") from error
    if result.returncode:
        raise QueryError("SQL worker exited before producing results")
    return json.loads(result.stdout)
