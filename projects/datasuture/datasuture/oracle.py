from collections import defaultdict
from collections.abc import Iterable

from .specification import Contract, Database, Entry, Pipeline


def latest_entries(entries: Iterable[Entry]) -> dict[tuple[int, int], Entry]:
    latest = {}
    for row in entries:
        key = (row.tenant, row.entry_id)
        if key not in latest or latest[key].revision < row.revision:
            latest[key] = row
    return latest


def expected_rows(pipeline: Pipeline, contract: Contract, database: Database) -> list[tuple]:
    confirmed = {(e.tenant, e.entry_id) for e in database.events if e.kind == "confirmed"}
    groups = defaultdict(list)
    for identity, row in latest_entries(database.entries).items():
        if row.state != "posted" or row.day < contract.start_day:
            continue
        if contract.requires_event and identity not in confirmed:
            continue
        dimensions = {
            "tenant": row.tenant, "entry_id": row.entry_id,
            "segment": row.segment, "period": row.day // 7,
        }
        groups[tuple(dimensions[key] for key in pipeline.keys)].append(row)

    result = []
    for key, members in sorted(groups.items()):
        values = [row.amount for row in members if row.amount is not None]
        measures = {
            "total_cents": sum(values) * contract.cents_per_unit if values else None,
            "entry_count": len(members),
            "known_count": len(values),
            "tenant_count": len({row.tenant for row in members}),
        }
        result.append(key + tuple(measures[name] for name in pipeline.measures))
    return result


def invariants(pipeline: Pipeline, rows: list[tuple], database: Database) -> list[str]:
    """Structural and conservation checks independent of the expected result."""
    width = len(pipeline.keys)
    keys = {row[:width] for row in rows}
    failures = []
    if len(keys) != len(rows):
        failures.append("output-grain uniqueness")
    indexes = {name: pipeline.columns.index(name) for name in pipeline.measures}
    count_index = indexes.get("entry_count")
    known_index = indexes.get("known_count")
    tenant_index = indexes.get("tenant_count")
    if count_index is not None:
        counts = [row[count_index] for row in rows]
        source_entities = {(row.tenant, row.entry_id) for row in database.entries}
        if any(count <= 0 for count in counts) or sum(counts) > len(source_entities):
            failures.append("source entity conservation")
    if known_index is not None:
        total_index = indexes["total_cents"]
        for row in rows:
            known_count = row[known_index]
            if (known_count < 0 or (known_count == 0) != (row[total_index] is None)
                    or (count_index is not None and known_count > row[count_index])):
                failures.append("known-amount conservation")
                break
    if tenant_index is not None:
        if any(not 0 < row[tenant_index] <= row[count_index] for row in rows):
            failures.append("tenant-count bounds")
    return failures
