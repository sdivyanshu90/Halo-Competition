from dataclasses import dataclass
from typing import Literal, NamedTuple

Grain = Literal["entry", "owner", "segment", "period", "portfolio"]


@dataclass(frozen=True)
class Pipeline:
    name: str
    split: str
    facts: str
    events: str
    grain: Grain

    @property
    def keys(self) -> tuple[str, ...]:
        return {
            "entry": ("tenant", "entry_id"),
            "owner": ("tenant",),
            "segment": ("tenant", "segment"),
            "period": ("period",),
            "portfolio": ("segment",),
        }[self.grain]

    @property
    def measures(self) -> tuple[str, ...]:
        return {
            "entry": ("total_cents",),
            "owner": ("total_cents", "entry_count"),
            "segment": ("total_cents", "entry_count", "known_count"),
            "period": ("total_cents", "known_count"),
            "portfolio": ("total_cents", "entry_count", "tenant_count"),
        }[self.grain]

    @property
    def columns(self) -> tuple[str, ...]:
        return self.keys + self.measures


PIPELINES = (
    Pipeline("invoice_ledger", "train", "invoices", "invoice_events", "entry"),
    Pipeline("merchant_revenue", "train", "purchases", "fulfillment", "owner"),
    Pipeline("trip_segments", "dev", "rides", "trip_events", "segment"),
    Pipeline("clinic_periods", "test", "claims", "adjudication", "period"),
    Pipeline("portfolio_sources", "fresh", "postings", "clearing", "portfolio"),
)
CHALLENGE = Pipeline("carrier_activity", "challenge", "consignments", "scan_events", "period")
BY_NAME = {pipeline.name: pipeline for pipeline in (*PIPELINES, CHALLENGE)}


class Entry(NamedTuple):
    tenant: int
    entry_id: int
    revision: int
    segment: str
    day: int
    amount: int | None
    state: str


class Event(NamedTuple):
    event_id: int
    tenant: int
    entry_id: int
    kind: str


@dataclass(frozen=True)
class Database:
    entries: tuple[Entry, ...]
    events: tuple[Event, ...]


@dataclass(frozen=True)
class Contract:
    start_day: int
    requires_event: bool
    cents_per_unit: int = 1


FACT_COLUMNS = """tenant INTEGER NOT NULL, entry_id INTEGER NOT NULL,
revision INTEGER NOT NULL, segment VARCHAR NOT NULL, day INTEGER NOT NULL,
amount BIGINT, state VARCHAR NOT NULL, PRIMARY KEY (tenant, entry_id, revision)"""
EVENT_COLUMNS = """event_id INTEGER PRIMARY KEY, tenant INTEGER NOT NULL,
entry_id INTEGER NOT NULL, kind VARCHAR NOT NULL"""
