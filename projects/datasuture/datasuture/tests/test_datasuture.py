from collections import Counter
from dataclasses import replace

from hypothesis import given, settings, strategies as st
import pytest

from datasuture.baselines import propose
from datasuture.corruption import transformation
from datasuture.dataset import audit, create_bundle, gold, load_bundle, train_rows
from datasuture.evaluation import parse_proposal, score
from datasuture.generation import generate, make_database
from datasuture.oracle import expected_rows
from datasuture.sandbox import parse_query, QueryError, run_sql
from datasuture.specification import Event

TASKS = generate(20261206)
FIRST = TASKS[0]


def test_bundle_integrity_and_split_audit(tmp_path):
    out = tmp_path / "pilot"
    create_bundle(out, 20261206, fresh=False)
    tasks = load_bundle(out)
    assert tasks == TASKS
    assert not audit(tasks + generate(20261209, fresh=True))["errors"]
    with (out / "problems.jsonl").open("a") as file:
        file.write("{}\n")
    with pytest.raises(ValueError, match="integrity"):
        load_bundle(out)


@given(st.integers(min_value=0, max_value=2**32), st.integers(min_value=0, max_value=len(TASKS)-1))
@settings(max_examples=16, deadline=None)
def test_independent_oracle_matches_sql_and_ignores_duplicate_events(seed, index):
    task = TASKS[index]
    db = make_database(seed, task.current.start_day, "random")
    expected = expected_rows(task.pipeline, task.current, db)
    event = db.events[0]
    replay = replace(db, events=db.events + (Event(999, *event[1:]),))
    assert expected == expected_rows(task.pipeline, task.current, replay)
    results = run_sql(task.pipeline, transformation(task.pipeline, task.current), [db, replay])
    assert all(Counter(map(tuple, row["rows"])) == Counter(expected) for row in results)


@pytest.mark.parametrize("sql", [
    "select * from pg_catalog.pg_tables",
    "select * from read_csv('missing.csv')",
    "select 1; select 2",
    "with recursive x as (select 1) select * from x",
    "select * from invoices, invoice_events",
    "select current_setting('threads')",
    "select * from 'missing.parquet'",
    "update invoices set amount = 0",
    "select * from invoices into temp output",
])
def test_query_policy_refuses_out_of_scope_sql(sql):
    with pytest.raises(QueryError):
        parse_query(sql, FIRST.pipeline)


def test_negative_controls_and_hidden_repair():
    damaged, optional, _, _, clean, change, ambiguous = TASKS[:7]
    assert score(damaged, gold(damaged))["success"]
    assert not score(optional, gold(damaged))["success"]
    assert score(clean, gold(clean))["success"]
    assert not score(change, gold(clean))["success"]
    assert score(ambiguous, gold(ambiguous))["success"]
    assert not score(ambiguous, {"status": "needs_clarification", "question": "Would you elaborate?"})["success"]
    assert not score(damaged, {"status": "repair", "sql": "SELECT 1"})["success"]


def test_constant_output_can_fit_sample_but_not_hidden():
    tenant, entry, _, _, _, amount, _ = FIRST.sample.entries[0]
    sql = f"SELECT {tenant} AS tenant, {entry} AS entry_id, {amount}::BIGINT AS total_cents"
    verdict = score(FIRST, {"status": "repair", "sql": sql})
    assert verdict["sample_matches"]
    assert verdict["hidden_matched"] == 0
    assert not verdict["success"]


def test_output_schema_and_bag_semantics():
    query = transformation(FIRST.pipeline, FIRST.current)
    reordered = f"SELECT * FROM ({query}) AS report ORDER BY tenant DESC, entry_id DESC"
    wrong_type = f"SELECT tenant, entry_id, CAST(total_cents AS VARCHAR) AS total_cents FROM ({query})"
    duplicates = f"SELECT a.* FROM ({query}) AS a JOIN ({query}) AS b ON a.tenant = b.tenant"
    assert score(FIRST, {"status": "repair", "sql": reordered})["success"]
    assert score(FIRST, {"status": "repair", "sql": wrong_type})["invariant_failures"] == ["output schema"]
    assert "output-grain uniqueness" in score(FIRST, {"status": "repair", "sql": duplicates})["invariant_failures"]


def test_response_and_advanced_baseline():
    with pytest.raises(ValueError):
        parse_proposal('{"status":"no_change","status":"repair"}')
    for task in TASKS[35:49]:
        assert score(task, propose(task.visible(), "grammar"))["success"]


def test_pairing_uses_identical_labels():
    import json

    tasks = [task for task in TASKS if task.pipeline.split == "train"]
    a, b = (list(train_rows(tasks, arm)) for arm in ("standard", "counterfactual"))
    assert a[:len(tasks)] == b[:len(tasks)]
    for index in (0, 1):
        distribution = lambda rows: Counter(
            json.dumps(json.loads(row["messages"][2]["content"])[index], sort_keys=True)
            for row in rows[len(tasks):]
        )
        assert distribution(a) == distribution(b)


def test_transfer_portable_replay_rejects_defects_and_accepts_reference():
    from datasuture.portable_transfer import execute
    from datasuture.transfer import cases, score_case, RETURNS, TARIFF
    for case in cases():
        domain, _, original, kind = case
        if kind == "repair":
            assert not score_case(case, {"status": kind, "sql": original}, executor=execute)
            reference = TARIFF if domain == "tariff" else RETURNS
            assert score_case(case, {"status": kind, "sql": reference}, executor=execute)
        elif kind == "no_change":
            assert score_case(case, {"status": kind}, executor=execute)
