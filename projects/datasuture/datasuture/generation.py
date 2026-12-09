from dataclasses import dataclass
from hashlib import sha256
from random import Random

from .corruption import FAMILIES, transformation
from .specification import Contract, Database, Entry, Event, EVENT_COLUMNS, FACT_COLUMNS, PIPELINES, Pipeline


@dataclass(frozen=True)
class Task:
    id: str
    group: str
    pipeline: Pipeline
    current: Contract
    alternative: Contract | None
    existing_sql: str
    status: str
    defects: tuple[str, ...]
    sample: Database
    hidden: tuple[Database, ...]
    pair: str | None

    def visible(self) -> dict:
        pipe = self.pipeline
        unit = "whole USD" if self.current.cents_per_unit == 100 else "USD cents"
        old_unit = "USD cents" if self.current.cents_per_unit == 100 else "whole USD"
        eligibility = (
            "Event eligibility is unspecified: the maintained records do not say whether a confirmed event is required."
            if self.alternative else
            "Require at least one confirmed event for the same tenant and entry." if self.current.requires_event else
            "Events are optional. Include eligible entries even when there are no events or only unconfirmed events."
        )
        measures = {
            "total_cents": "total_cents is the sum of known amounts in USD cents (BIGINT). Use NULL when all amounts in a group are unknown.",
            "entry_count": "entry_count counts included entries, including unknown amounts (BIGINT).",
            "known_count": "known_count counts included entries with a known amount (BIGINT).",
            "tenant_count": "tenant_count counts distinct tenants among included entries (BIGINT).",
        }
        dimensions = ", ".join(pipe.keys)
        period = " The zero-indexed period is the integer quotient of day divided by seven." if "period" in pipe.keys else ""
        return {
            "previous_schema": {
                pipe.facts: FACT_COLUMNS, pipe.events: EVENT_COLUMNS + ", UNIQUE (tenant, entry_id)",
            },
            "current_schema": {pipe.facts: FACT_COLUMNS, pipe.events: EVENT_COLUMNS},
            "migration": f"Source amount previously stored {old_unit} and now stores {unit}. Multiple event records can now reference an entry. Day is a nonnegative integer.",
            "existing_sql": self.existing_sql,
            "business_contract": (
                f"Use only the latest revision (largest revision per tenant and entry_id), then require state posted "
                f"and day >= {self.current.start_day}. {eligibility} Emit only groups with included entries, "
                f"at grain ({dimensions}).{period} " + " ".join(measures[name] for name in pipe.measures)
            ),
            "preserved_invariants": [
                "Use tenant and entry_id together as entity identity.",
                "The result contains one row per required output group. Events never multiply an entry.",
                "Keep NULL distinct from zero and preserve negative amounts.",
                "Preserve the output names and order. Output row ordering is immaterial.",
            ],
            "columns": pipe.columns,
            "sample_records": {pipe.facts: self.sample.entries, pipe.events: self.sample.events},
        }


def stable_seed(*parts: object) -> int:
    return int.from_bytes(sha256(repr(parts).encode()).digest()[:8], "big")


def make_database(seed: int, start: int, scenario: str) -> Database:
    rng = Random(seed)
    if scenario == "empty":
        return Database((), ())
    tenant = rng.randrange(100, 9000)
    entry_id = rng.randrange(100, 9000)
    rows = []
    events = []

    def add(t, i, revision, segment, day, amount, state="posted"):
        rows.append(Entry(t, i, revision, segment, day, amount, state))

    def event(t, i, kind):
        events.append(Event(len(events) + 1, t, i, kind))

    if scenario == "sample":
        add(tenant, entry_id, 1, "core", start, rng.randrange(40, 100))
        event(tenant, entry_id, "confirmed")
        return Database(tuple(rows), tuple(events))

    # Correlated edge cases coexist in the same database, with fresh identities and values.
    first = rng.randrange(40, 200)
    add(tenant, entry_id, 1, "core", start, first)
    add(tenant, entry_id, 2, "core", start, first + 11)
    add(tenant, entry_id + 1, 1, "core", start, -rng.randrange(2, 38))
    add(tenant + 1, entry_id, 1, "core", start, rng.randrange(201, 500))
    add(tenant + 2, entry_id + 2, 1, "unknown", start + 14, None)
    add(tenant, entry_id + 3, 1, "core", start, 117)
    add(tenant, entry_id + 3, 2, "core", start, 0, "void")
    add(tenant, entry_id + 4, 1, "core", start - 1, 203)
    add(tenant + 3, entry_id + 5, 1, "zero", start + 28, 0)
    for t, i in [(tenant, entry_id), (tenant, entry_id + 1), (tenant + 2, entry_id + 2),
                 (tenant, entry_id + 3), (tenant, entry_id + 4), (tenant + 3, entry_id + 5)]:
        event(t, i, "confirmed")
    event(tenant, entry_id, "confirmed")
    event(tenant + 1, entry_id, "pending")
    event(tenant + 99, entry_id + 99, "confirmed")
    if scenario == "no_events":
        events.clear()
    if scenario == "random":
        for offset in range(10, rng.randrange(13, 23)):
            t = tenant + rng.randrange(4)
            amount = rng.choice([None, 0, rng.randrange(-700, 701)])
            add(t, entry_id + offset, 1, rng.choice(["core", "new", "trial"]),
                start + rng.randrange(-3, 11), amount, rng.choice(["posted", "posted", "void"]))
            if rng.randrange(3):
                event(t, entry_id + offset, rng.choice(["confirmed", "confirmed", "pending"]))
    rng.shuffle(rows)
    rng.shuffle(events)
    return Database(tuple(rows), tuple(events))


TRAIN_COMPOUNDS = (("units", "nulls"), ("cardinality", "filter"), ("dedup", "aggregate"))
DEV_COMPOUNDS = (("units", "dedup"), ("nulls", "aggregate"), ("filter", "dedup"))
TEST_COMPOUNDS = (("cardinality", "dedup"), ("units", "filter"), ("nulls", "cardinality"))
FRESH_COMPOUNDS = (("aggregate", "cardinality"), ("filter", "nulls"), ("units", "aggregate"))

GROUPS = {"train": 16, "dev": 12, "test": 16, "fresh": 8}


def generate(seed: int, *, fresh: bool = False) -> list[Task]:
    tasks = []
    for pipe in PIPELINES:
        if (pipe.split == "fresh") != fresh:
            continue
        compounds = {"train": TRAIN_COMPOUNDS, "dev": DEV_COMPOUNDS,
                     "test": TEST_COMPOUNDS, "fresh": FRESH_COMPOUNDS}[pipe.split]
        for index in range(GROUPS[pipe.split]):
            group = f"{pipe.name}-{index:02d}"
            start = 20 + index
            current = Contract(start, True, 100 if index % 2 else 1)
            other = Contract(start, False, current.cents_per_unit)
            sample = make_database(stable_seed(seed, group, "visible"), start, "sample")
            hidden = tuple(
                make_database(stable_seed(seed, group, "private", slot), start, scenario)
                for slot, scenario in enumerate(["edge", "random", "random", "no_events", "empty"])
            )
            repair_cases = (
                ("single", (FAMILIES[index % len(FAMILIES)],)),
                ("compound", compounds[index % len(compounds)]),
                ("control", ()),
            )
            for name, defects in repair_cases:
                case = f"{group}-{name}"
                sql = transformation(pipe, current, defects)
                for variant, contract in enumerate((current, other)):
                    status = "repair" if defects or variant else "no_change"
                    tasks.append(Task(f"{case}-{variant}", group, pipe, contract, None, sql,
                                      status, defects, sample, hidden, case))
            tasks.append(Task(f"{group}-ambiguous", group, pipe, current, other,
                              transformation(pipe, current), "needs_clarification", (),
                              sample, hidden, None))
    return tasks
