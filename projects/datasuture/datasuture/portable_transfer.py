"""Install-free transfer replay on the common SQLite/DuckDB SELECT subset."""
import argparse
import json
from pathlib import Path
import sqlite3

from .io import read_rows
from .transfer import PIPES, SCHEMAS, cases, expected, score_case


def execute(domain, sql, databases):
    if len(sql.encode()) > 12000:
        return False
    pipe = PIPES[domain]
    functions = {"abs", "avg", "coalesce", "count", "max", "min", "row_number", "sum"}
    def authorize(action, first, second, database, trigger):
        allowed = (action == sqlite3.SQLITE_SELECT or
                   action == sqlite3.SQLITE_READ and first in {pipe.facts, pipe.events} or
                   action == sqlite3.SQLITE_FUNCTION and second in functions)
        return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY
    columns = ["zone", "charge"] if domain == "tariff" else ["store", "net"]
    for db in databases:
        conn = sqlite3.connect(":memory:")
        try:
            for name, schema, rows in zip((pipe.facts, pipe.events), SCHEMAS[domain],
                                          (db.entries, db.events), strict=True):
                conn.execute(f"CREATE TABLE {name} ({schema})")
                if rows:
                    params = ", ".join("?" for _ in rows[0])
                    conn.executemany(f"INSERT INTO {name} VALUES ({params})", rows)
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1048576)
            conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 64)
            conn.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 1)
            conn.set_authorizer(authorize)
            budget = iter(range(200))
            conn.set_progress_handler(lambda: next(budget, None) is None, 500)
            cursor = conn.execute(sql)
            if [col[0] for col in cursor.description or ()] != columns:
                return False
            result = cursor.fetchmany(513)
            if len(result) > 512 or any(type(v) is not int for row in result for v in row):
                return False
            if sorted(result) != expected(domain, db):
                return False
        except (sqlite3.Error, ValueError, OverflowError):
            return False
        finally:
            conn.close()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = list(read_rows(args.predictions))
    responses = {r["id"]: r["response"] for r in rows}
    ids = {f"{domain}-{name}" for domain,name,_,_ in cases()}
    if set(responses) != ids or len(rows) != len(ids):
        raise ValueError("expected every unique transfer case")
    results = []
    for case in cases():
        identifier = f"{case[0]}-{case[1]}"
        results.append({"id": identifier, "expected": case[-1],
                        "success": score_case(case, responses[identifier], executor=execute)})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
