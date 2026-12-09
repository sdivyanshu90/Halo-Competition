from .specification import Contract, Pipeline

FAMILIES = ("units", "cardinality", "nulls", "filter", "dedup", "aggregate")


def transformation(pipeline: Pipeline, contract: Contract, defects: tuple[str, ...] = ()) -> str:
    factor = (100 if contract.cents_per_unit == 1 else 1) if "units" in defects else contract.cents_per_unit
    amount = "f.amount" if factor == 1 else f"f.amount * {factor}"
    amount = f"COALESCE({amount}, 0)" if "nulls" in defects else amount
    join_condition = "e.tenant = f.tenant AND e.entry_id = f.entry_id AND e.kind = 'confirmed'"
    predicate = f"EXISTS (SELECT 1 FROM {pipeline.events} AS e WHERE {join_condition})"
    join = ""
    if "cardinality" in defects:
        join_kind = "JOIN" if contract.requires_event else "LEFT JOIN"
        join = f" {join_kind} {pipeline.events} AS e ON {join_condition}"
    event_filter = f" AND {predicate}" if contract.requires_event and not join else ""
    source = pipeline.facts
    prefix = ""
    if "dedup" not in defects:
        prefix = (
            "WITH latest AS (\n"
            f"  SELECT * FROM {pipeline.facts}\n"
            "  QUALIFY ROW_NUMBER() OVER (PARTITION BY tenant, entry_id ORDER BY revision DESC) = 1\n"
            ")\n"
        )
        source = "latest"
    names = {"period": "f.day // 7 AS period"}
    keys = ", ".join(names.get(key, f"f.{key}") for key in pipeline.keys)
    grouping = ", ".join(f"f.{key}" if key != "period" else "f.day // 7" for key in pipeline.keys)
    aggregate = "COUNT" if "aggregate" in defects else "SUM"
    measures = {
        "total_cents": f"CAST({aggregate}({amount}) AS BIGINT) AS total_cents",
        "known_count": "COUNT(f.amount) AS known_count",
        "entry_count": "COUNT(*) AS entry_count",
        "tenant_count": "COUNT(DISTINCT f.tenant) AS tenant_count",
    }
    projection = ", ".join(measures[name] for name in pipeline.measures)
    state = "state IN ('posted', 'void')" if "filter" in defects else "state = 'posted'"
    return (
        f"{prefix}SELECT {keys},\n       {projection}\n"
        f"FROM {source} AS f{join}\n"
        f"WHERE f.day >= {contract.start_day} AND f.{state}{event_filter}\nGROUP BY {grouping}"
    )
