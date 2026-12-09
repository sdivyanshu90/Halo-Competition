"""Private DuckDB worker. Only the parent owns fixtures and score decisions."""

import json
import resource
import sys

import duckdb

from .sandbox import MAX_RESULT_ROWS
from .specification import BY_NAME, EVENT_COLUMNS, FACT_COLUMNS


def main() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (8, 9))
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024**2, 1536 * 1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    request = json.load(sys.stdin)
    name = request["pipeline"]
    if name in BY_NAME:
        pipeline = BY_NAME[name]
        fact_columns, event_columns = FACT_COLUMNS, EVENT_COLUMNS
    else:
        from .transfer import PIPES, SCHEMAS
        pipeline = PIPES[name]
        fact_columns, event_columns = SCHEMAS[name]
    results = []
    with duckdb.connect(":memory:", config={
        "enable_external_access": "false", "autoload_known_extensions": "false",
        "autoinstall_known_extensions": "false", "allow_unsigned_extensions": "false",
        "threads": "1", "memory_limit": "96MB", "max_temp_directory_size": "0MB",
    }) as connection:
        connection.execute("SET lock_configuration = true")
        connection.execute(f"CREATE TABLE {pipeline.facts} ({fact_columns})")
        connection.execute(f"CREATE TABLE {pipeline.events} ({event_columns})")
        for entries, events in request["databases"]:
            try:
                if entries:
                    fact_params = ", ".join("?" for _ in entries[0])
                    connection.executemany(f"INSERT INTO {pipeline.facts} VALUES ({fact_params})", entries)
                if events:
                    connection.executemany(f"INSERT INTO {pipeline.events} VALUES (?, ?, ?, ?)", events)
                statements = connection.extract_statements(request["sql"])
                if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                    raise ValueError("DuckDB expected a single SELECT statement")
                cursor = connection.execute(request["sql"])
                columns = [column[0] for column in cursor.description]
                types = [str(column[1]) for column in cursor.description]
                rows = cursor.fetchmany(MAX_RESULT_ROWS + 1)
                if len(rows) > MAX_RESULT_ROWS:
                    raise ValueError("result row cap exceeded")
                # Unsupported result objects will fail the scorer's output-type contract.
                results.append({"columns": columns, "types": types, "rows": rows})
            except (duckdb.Error, ValueError) as error:
                results.append({"error": str(error)[:500]})
            finally:
                connection.execute(f"DELETE FROM {pipeline.facts}")
                connection.execute(f"DELETE FROM {pipeline.events}")
    print(json.dumps(results, default=str))


if __name__ == "__main__":
    main()
