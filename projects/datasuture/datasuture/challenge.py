"""Independent query layout for the structural transfer development probe."""

from .generation import Task, make_database, stable_seed
from .specification import CHALLENGE, Contract

SEED = 20261212
SINGLES = ("cardinality", "units", "nulls", "aggregate", "dedup", "filter")
COMPOUNDS = (("dedup", "nulls", "cardinality"), ("units", "cardinality", "aggregate"),
             ("aggregate", "filter", "dedup"))


def legacy_query(contract: Contract, defects: tuple[str, ...], *, filtered_join: bool) -> str:
    comparison = "<" if "dedup" in defects else ">"
    scale = contract.cents_per_unit
    unit = "x.amount * 10" if "units" in defects else f"x.amount * {scale}"
    measure = f"CASE WHEN x.amount IS NULL THEN 0 ELSE {unit} END" if "nulls" in defects else unit
    start = contract.start_day - (1 if "filter" in defects else 0)
    event_key = "tenant, entry_id, event_id" if "cardinality" in defects else "tenant, entry_id"
    join = "JOIN" if contract.requires_event else "LEFT JOIN"
    mode = " AND confirmed.entry_id IS NOT NULL" if filtered_join and contract.requires_event else ""
    join = "LEFT JOIN" if filtered_join else join
    aggregator = "MAX" if "aggregate" in defects else "SUM"
    return f"""WITH deduplicated AS (
    SELECT x.tenant, x.entry_id, x.day, x.state, x.amount,
           {measure} AS net_cents
    FROM consignments AS x
    WHERE NOT EXISTS (
        SELECT 1 FROM consignments AS other
        WHERE other.tenant = x.tenant AND other.entry_id = x.entry_id
          AND other.revision {comparison} x.revision
    )
), confirmed AS (
    SELECT DISTINCT {event_key} FROM scan_events WHERE kind = 'confirmed'
), qualifying AS (
    SELECT d.day // 7 AS period, d.net_cents, d.amount
    FROM deduplicated AS d
    {join} confirmed ON confirmed.tenant = d.tenant AND confirmed.entry_id = d.entry_id
    WHERE d.day >= {start} AND d.state = 'posted'{mode}
)
SELECT period, CAST({aggregator}(net_cents) AS BIGINT) AS total_cents,
       COUNT(amount) AS known_count
FROM qualifying GROUP BY period"""


def challenge(seed: int = SEED) -> list[Task]:
    tasks = []
    for index in range(12):
        group = f"{CHALLENGE.name}-{index:02d}"
        start = 20 + index
        current = Contract(start, True, 100 if index % 2 else 1)
        alternate = Contract(start, False, current.cents_per_unit)
        sample = make_database(stable_seed(seed, group, "visible"), start, "sample")
        hidden = tuple(
            make_database(stable_seed(seed, group, "private", slot), start, profile)
            for slot, profile in enumerate(("edge", "random", "random", "no_events", "empty"))
        )
        for name, defects in (("single", (SINGLES[index % len(SINGLES)],)),
                              ("compound", COMPOUNDS[index % len(COMPOUNDS)]), ("control", ())):
            case = f"{group}-{name}"
            sql = legacy_query(current, defects, filtered_join=bool(index % 2))
            for variant, contract in enumerate((current, alternate)):
                status = "repair" if defects or variant else "no_change"
                tasks.append(Task(f"{case}-{variant}", group, CHALLENGE, contract, None, sql,
                                  status, defects, sample, hidden, case))
        tasks.append(Task(f"{group}-ambiguous", group, CHALLENGE, current, alternate,
                          legacy_query(current, (), filtered_join=bool(index % 2)),
                          "needs_clarification", (), sample, hidden, None))
    return tasks
