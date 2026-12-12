"""Execute complete proposed repairs on isolated in-memory ledgers and compare with a Python fold."""

import argparse
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .migrations import DIMENSIONS, SPLITS, evaluation, expected, sql


def fixtures(group):
    """No record from these ledgers appears in the model input."""
    rng = random.Random("events/" + group)
    yield [], []
    yield [(31, 29, 113, 2), (32, 30, -11, 1)], []
    for replicate in range(4):
        ids = rng.sample(range(40, 2000), 9)
        buckets = rng.sample(range(70, 400), 7)
        entries = [
            (rid, buckets[i % len(buckets)], rng.choice([-1, 1]) * rng.randint(27, 555), rng.randint(2, 11))
            for i, rid in enumerate(ids)
        ]
        a, b, c, d, e, _, _, h, j = ids
        delta = 7 + 5 * replicate
        feed = [
            (a, 3, 1, 10, 1),
            (a, 3, 5, delta, 1),
            (a, 7, 2, -5, 1),
            (b, 3, 1, delta, 1),
            (b, 3, 3, 33, 0),
            (c, 4, 3, delta, 0),
            (d, 1, 2, None, 1),
            (e, 3, 9, delta, 1),
            (e, 3, 1, -5, 0),
            (h, 9, 2, 0, 1),
            (h, 19, 1, -delta, 1),
            (j, 6, 2, 3, 1),
        ]
        if replicate > 0:
            for i in [a, b, c, d, e, h, j]:
                for key in range(24, rng.randrange(25, 28)):
                    for ver in rng.sample(range(1, 12), rng.randrange(1, 5)):
                        feed.append((i, key, ver, rng.choice([None, rng.randrange(-30, 80)]), rng.randrange(2)))
        rng.shuffle(entries)
        rng.shuffle(feed)
        yield entries, feed


def reference(data, state):
    history, status, basis, coverage, direction = state
    if any(type(bit) is not bool for bit in state):
        raise ValueError("need a fully determined contract")
    entries, feed = data
    totals = defaultdict(int)
    for rid, bucket, price, units in entries:
        adjustments = [r for r in feed if r[0] == rid]
        if history:
            by_key = {}
            for rec in sorted(adjustments, key=lambda t: t[2]):
                by_key[rec[1]] = rec
            adjustments = list(by_key.values())
        eligible = [rec for rec in adjustments if not status or rec[4]]
        if not coverage and not eligible:
            continue
        amount = price * units if basis else price
        delta = sum(rec[3] for rec in eligible if rec[3] is not None)
        totals[bucket] += amount + (delta if direction else -delta)
    return sorted(totals.items())


def execute(columns, query, data):
    """Run one read-only SQLite statement with a fixed instruction and output limit."""
    if type(query) is not str or len(query.encode("utf-8", errors="replace")) > 8000:
        return None
    if not all(re.fullmatch("[a-z_]+", name) for name in columns) or len(set(columns)) != 10:
        raise ValueError("invalid generated schema")
    facts, events, bucket, units, change, rid, price, tag, version, flag = columns
    allowed = {
        "abs",
        "avg",
        "round",
        "iif",
        "first_value",
        "last_value",
        "lag",
        "lead",
        "total",
        "coalesce",
        "count",
        "max",
        "min",
        "row_number",
        "sum",
        "ifnull",
        "nullif",
        "dense_rank",
        "rank",
    }

    def permit(op, first, second, _db, _source):
        ok = (
            op == sqlite3.SQLITE_SELECT
            or (op == sqlite3.SQLITE_READ and first in {facts, events})
            or (op == sqlite3.SQLITE_FUNCTION and second in allowed)
        )
        return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY

    db = sqlite3.connect(":memory:")
    try:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute(
            f"CREATE TABLE {facts} ({rid} INTEGER PRIMARY KEY,{bucket} INTEGER,{price} INTEGER,{units} INTEGER)"
        )
        db.execute(
            f"CREATE TABLE {events} ({rid} INTEGER,{tag} INTEGER,{version} INTEGER,{change} INTEGER,{flag} INTEGER, UNIQUE({rid},{tag},{version}))"
        )
        db.executemany(f"INSERT INTO {facts} VALUES (?,?,?,?)", data[0])
        db.executemany(f"INSERT INTO {events} VALUES (?,?,?,?,?)", data[1])
        db.execute("PRAGMA query_only=ON")
        for category, bound in [
            (sqlite3.SQLITE_LIMIT_LENGTH, 65536),
            (sqlite3.SQLITE_LIMIT_SQL_LENGTH, 8000),
            (sqlite3.SQLITE_LIMIT_ATTACHED, 0),
            (sqlite3.SQLITE_LIMIT_COLUMN, 32),
            (sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 56),
            (sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 4),
            (sqlite3.SQLITE_LIMIT_VDBE_OP, 20000),
            (sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 16),
        ]:
            db.setlimit(category, bound)
        db.set_authorizer(permit)
        budget = iter(range(600))
        db.set_progress_handler(lambda: next(budget, None) is None, 500)
        cursor = db.execute(query)
        if [c[0].lower() for c in cursor.description or ()] != [bucket, "total"]:
            return None
        result = cursor.fetchmany(33)
        if len(result) > 32 or any(type(v) is not int for r in result for v in r):
            return None
        return sorted(result)
    except (sqlite3.Error, ValueError, OverflowError, UnicodeError, MemoryError):
        return None
    finally:
        db.close()


def validate(rows):
    examples = set()
    counts = Counter()
    for r in rows:
        if r["id"] in examples:
            raise ValueError("duplicate training or evaluation task")
        examples.add(r["id"])
        gold = expected(r)
        counts[gold["status"]] += 1
        old, new = r["before"], r["after"]
        dbs = list(fixtures(r["group"]))
        if None in new:
            other = list(new)
            dim = other.index(None)
            outcomes = []
            for v in (True, False):
                other[dim] = v
                outcomes.append([reference(d, other) for d in dbs])
            if outcomes[0] == outcomes[1]:
                raise ValueError("unjustified clarification")
            continue
        old_expected = [reference(d, old) for d in dbs]
        new_expected = [reference(d, new) for d in dbs]
        if (old_expected != new_expected) != (gold["status"] == "repair"):
            raise ValueError("spurious repair")
        for query, truth in [
            (r["deployed"], old_expected),
            (sql(r["columns"], new), new_expected),
            (sql(r["columns"], new, alternative=True), new_expected),
        ]:
            if [execute(r["columns"], query, d) for d in dbs] != truth:
                raise ValueError(("query and independent oracle disagree", r["id"], query))
    return dict(counts)


def parse(raw, *, relaxed=True, propose=False):
    if not isinstance(raw, str) or len(raw) > 10000:
        return None
    if relaxed:
        # Accept one fenced answer with commentary. Never combine answers, complete a
        # partial statement or change any SQL. Literal newlines inside strings are common.
        match = re.search(r"\x60{3}(?:json|sql)?\s+(.+?)\s*\x60{3}", raw, re.IGNORECASE | re.DOTALL)
        if match:
            if raw.count("\x60\x60\x60") != 2 or any(c in raw[: match.start()] + raw[match.end() :] for c in "{}"):
                return None
            raw = match.group(1)
        if re.match(r"^\s*(?:SELECT|WITH)\b", raw, re.IGNORECASE):
            return {"status": "query" if propose else "repair", "sql": raw}
    try:
        pairs = json.loads(raw, object_pairs_hook=list, strict=not relaxed)
        if type(pairs) is not list or not all(type(x) is tuple for x in pairs):
            return None
        if relaxed and propose and sum(k == "status" and isinstance(v, str) for k, v in pairs) == 1:
            # Some replies use "status" for both the action and an explanatory
            # object about eligibility. Retain exactly one string action and one
            # SQL field. Never decide between conflicting string actions or queries.
            pairs = [(k, v) for k, v in pairs if not (k == "status" and isinstance(v, list))]
        if len(dict(pairs)) != len(pairs):
            return None
        record = dict(pairs)
    except (ValueError, RecursionError, TypeError):
        return None
    status = record.get("status")
    if status == ("query" if propose else "repair") and type(record.get("sql")) is str:
        keys = {"status", "sql"}
    elif not propose and status == "no_change":
        keys = {"status"}
    elif status == "needs_clarification" and record.get("field") in DIMENSIONS:
        keys = {"status", "field"}
    else:
        return None
    if not relaxed and set(record) != keys:
        return None
    if status not in ("repair", "query") and "sql" in record:
        return None
    return {k: record[k] for k in keys}


def clarification_first(zero, few):
    """Select between two unedited replies, without the contract key, SQL or any database."""
    replies = []
    for first, second in zip(zero, few, strict=True):
        if first["id"] != second["id"]:
            raise ValueError("misaligned migration proposals")
        parsed = parse(first["raw"], propose=True)
        ask = parsed is not None and parsed["status"] == "needs_clarification"
        replies.append(first if ask else second)
    return replies


def probes():
    """Public comparison ledgers. Neither target states nor test records are used."""
    yield [(601, 1, 20, 2), (602, 2, 7, 3)], []
    yield (
        [(701, 4, 17, 3), (702, 8, 23, 4), (703, 9, 102, 1)],
        [
            (701, 9, 5, 21, 1),
            (701, 9, 2, 3, 1),
            (701, 3, 1, -8, 1),
            (702, 2, 7, 19, 0),
            (702, 2, 5, 7, 1),
            (703, 3, 2, None, 1),
        ],
    )


def decide(columns, deployed, raw):
    """Use only public schema, existing query and unedited response to decide whether to write."""
    pred = parse(raw, propose=True)
    if not pred or pred["status"] != "query":
        return pred
    same = True
    for data in probes():
        old = execute(columns, deployed, data)
        if old is None:
            raise ValueError("the deployed query did not execute")
        proposed = execute(columns, pred["sql"], data)
        if proposed is None:
            return {"status": "invalid_query", "sql": pred["sql"]}
        same &= old == proposed
    return {"status": "no_change"} if same else {"status": "repair", "sql": pred["sql"]}


def score(row, raw):
    gold = expected(row)
    propose = row.get("propose", False)
    parsed = parse(raw, propose=propose)
    pred = decide(row["columns"], row["deployed"], raw) if propose else parsed
    expected_status = gold["status"]
    repair = expected_status == "repair"
    result = {
        "id": row["id"],
        "kind": row["stratum"],
        "expected": expected_status,
        "predicted": pred["status"] if pred else "invalid",
        "exact": False,
        "strict": False,
        "passed": 0,
        "checked": 0,
        "invalid_sql": False,
    }
    if parsed and "sql" in parsed:
        for data in fixtures(row["group"]):
            result["checked"] += 1
            actual = execute(row["columns"], parsed["sql"], data)
            result["invalid_sql"] |= actual is None
            if expected_status != "needs_clarification" and actual == reference(data, row["after"]):
                result["passed"] += 1
        result["exact"] = result["predicted"] == expected_status and result["passed"] == result["checked"]
    elif pred and not repair:
        result["exact"] = pred == gold
    result["strict"] = result["exact"] and parse(raw, relaxed=False, propose=propose) == parsed
    return result


def report(rows, predictions):
    if (
        not rows
        or [r["id"] for r in rows] != [p["id"] for p in predictions]
        or len(rows) != len({r["id"] for r in rows})
    ):
        raise ValueError("incomplete or reordered response file")
    group_checks = defaultdict(list)
    metrics = defaultdict(Counter)
    details = []
    for row, pred in zip(rows, predictions, strict=True):
        r = score(row, pred["raw"])
        details.append(r)
        group_checks[row["group"]].append(r["exact"])
        for tag in ["total", row["part"], str(row["seed"]), row["stratum"], r["expected"]]:
            metrics[tag].update(
                n=1,
                exact=r["exact"],
                strict=r["strict"],
                invalid_sql=r["invalid_sql"],
                status_right=r["expected"] == r["predicted"],
                changes=r["predicted"] == "repair",
                invalid=r["predicted"] == "invalid",
                tokens=pred.get("generated_tokens", 0),
            )
    if any(len(v) != 6 for v in group_checks.values()):
        raise ValueError("a panel is incomplete")
    metrics["total"]["all_six"] = sum(all(v) for v in group_checks.values())
    metrics["total"]["groups"] = len(group_checks)
    return {"scores": dict(metrics), "details": details}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--split", choices=SPLITS, default="dev")
    cli.add_argument("--groups", type=int, default=4)
    cli.add_argument("--mixed", action="store_true")
    cli.add_argument("--propose", action="store_true")
    cli.add_argument("--blind", action="store_true", help="Keep the deployed SQL out of all model messages")
    cli.add_argument("--fresh-seeds", nargs="+", type=int)
    args = cli.parse_args()
    cases = evaluation(
        args.split, args.groups, seeds=args.fresh_seeds, mixed=args.mixed, propose=args.propose, blind=args.blind
    )
    for arm in ("base", "adapter"):
        records = [json.loads(s) for s in (args.folder / (arm + ".jsonl")).read_text().splitlines()]
        sys.stdout.write(json.dumps({arm: report(cases, records)["scores"]}, indent=2) + "\n")
