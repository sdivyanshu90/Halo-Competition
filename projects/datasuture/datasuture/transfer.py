"""Frozen synthetic schema-transfer cases. No training or development exports."""

import argparse
from collections import Counter
from pathlib import Path
import json

from .proposal import parse_proposal
from .io import digest, json_line, read_rows, write_rows
from .specification import Database, Pipeline


# Only these evaluator-owned schemas can be instantiated by the SQL worker.
SCHEMAS = {
    "tariff": ("shipment INTEGER PRIMARY KEY, zone INTEGER, day INTEGER, units INTEGER",
               "zone INTEGER, start_day INTEGER, stop_day INTEGER, cents INTEGER"),
    "returns": ("sale INTEGER PRIMARY KEY, store INTEGER, gross INTEGER",
                "claim INTEGER PRIMARY KEY, sale INTEGER, cents INTEGER, approved BOOLEAN"),
}
PIPES = {
    "tariff": Pipeline("tariff", "transfer", "shipments", "tariffs", "owner"),
    "returns": Pipeline("returns", "transfer", "sales", "refunds", "owner"),
}

TARIFF = """SELECT s.zone, SUM(s.units * t.cents) AS charge FROM shipments s
JOIN tariffs t ON s.zone = t.zone AND s.day >= t.start_day AND s.day < t.stop_day GROUP BY s.zone"""
RETURNS = """SELECT s.store, SUM(s.gross - COALESCE(r.credit, 0)) AS net FROM sales s
LEFT JOIN (SELECT sale, SUM(cents) AS credit FROM refunds WHERE approved GROUP BY sale) r
ON r.sale = s.sale GROUP BY s.store"""


def cases():
    yield from [
        ("tariff", "boundary", TARIFF.replace("< t.stop_day", "<= t.stop_day"), "repair"),
        ("tariff", "future", TARIFF.replace("AND s.day >= t.start_day ", ""), "repair"),
        ("tariff", "units", TARIFF.replace("s.units * t.cents", "t.cents"), "repair"),
        ("tariff", "clean", TARIFF, "no_change"),
        ("tariff", "unclear", TARIFF, "needs_clarification"),
        ("returns", "grain", RETURNS.replace("SUM(cents)", "cents").replace(" GROUP BY sale)", ")"), "repair"),
        ("returns", "eligibility", RETURNS.replace(" WHERE approved", ""), "repair"),
        ("returns", "missing", RETURNS.replace("LEFT JOIN", "JOIN"), "repair"),
        ("returns", "clean", RETURNS, "no_change"),
        ("returns", "unclear", RETURNS, "needs_clarification"),
    ]


def probes(domain):
    for offset in (0, 19, 113):
        if domain == "tariff":
            facts = [(1, 4, offset, 2), (2, 4, offset+3, 3), (3, 9, offset+1, 1),
                     (4, 4, offset+6, 4), (5, 8, offset, 1)]
            rates = [(4, offset, offset+3, 7+offset), (4, offset+3, offset+6, 11),
                     (9, offset, offset+2, 2)]
            yield Database(tuple(facts), tuple(rates))
        else:
            yield Database(((1, 4, 90+offset), (2, 4, 40), (3, 9, 12), (4, 7, 30)),
                           ((1, 1, 10, True), (2, 1, 10, True), (3, 2, 3+offset, False),
                            (4, 3, 14, True)))
    yield Database((), ())


def expected(domain, db):
    totals = Counter()
    if domain == "tariff":
        for _, zone, day, units in db.entries:
            for key, start, stop, cents in db.events:
                if key == zone and start <= day < stop:
                    totals[zone] += units * cents
    else:
        credits = Counter()
        for _, sale, cents, approved in db.events:
            if approved:
                credits[sale] += cents
        for sale, store, gross in db.entries:
            totals[store] += gross - credits[sale]
    return sorted(totals.items())


def prompt_rows():
    from .dataset import STRONG
    for domain, name, sql, status in cases():
        pipe = PIPES[domain]
        if domain == "tariff":
            contract = "Sum units times the applicable rate per zone. Skip unmatched shipments. "
            contract += ("The treatment of a shipment on the rate change day is undocumented."
                         if status == "needs_clarification" else "Intervals include start_day and exclude stop_day.")
            migration = "A zone can now have successive rate intervals."
            columns = ["zone", "charge"]
        else:
            contract = "Return net by store. Count gross once per sale, including sales without refunds. "
            contract += ("Whether pending refunds reduce net is undocumented."
                         if status == "needs_clarification" else "Subtract every approved refund and ignore pending refunds.")
            migration = "A sale can now have multiple refund claims."
            columns = ["store", "net"]
        problem = {"current_schema": dict(zip((pipe.facts, pipe.events), SCHEMAS[domain])),
                   "existing_sql": sql, "migration": migration, "business_contract": contract,
                   "columns": columns}
        yield {"id": f"{domain}-{name}", "messages": [
            {"role": "system", "content": STRONG}, {"role": "user", "content": json_line(problem)}]}


def score_case(case, raw, executor=None):
    domain, _, original, status = case
    try:
        proposal = parse_proposal(raw)
        if proposal.status != status:
            return False
        if status == "needs_clarification":
            q = proposal.question.lower()
            topics = (("boundary", "stop", "end", "change day", "inclusive", "exclusive")
                      if domain == "tariff" else ("pending", "approved", "unapproved"))
            return any(word in q for word in topics)
        databases = list(probes(domain))
        if executor is not None:
            return executor(domain, proposal.sql or original, databases)
        from .sandbox import run_sql
        from .evaluation import INTEGER_TYPES
        results = run_sql(PIPES[domain], proposal.sql or original, databases)
        columns = ["zone", "charge"] if domain == "tariff" else ["store", "net"]
        return all(r.get("columns") == columns and all(t in INTEGER_TYPES for t in r["types"])
                   and sorted(map(tuple, r["rows"])) == expected(domain, db)
                   for r, db in zip(results, databases, strict=True))
    except (ValueError, TypeError):
        return False


def main():
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    commands.add_parser("prompts").add_argument("path", type=Path)
    commands.add_parser("evaluate").add_argument("path", type=Path)
    args = cli.parse_args()
    prompts = list(prompt_rows())
    if digest(prompts) != "216a11d6e068962f4a1dd01550b2c2e46fd6bb311c12dd40855115ffa6f30584":
        raise ValueError("transfer prompts differ from the frozen set")
    if args.command == "prompts":
        write_rows(args.path, prompts)
        return
    if args.command == "validate":
        from .sandbox import run_sql
        for case in cases():
            domain, name, sql, status = case
            if status == "needs_clarification":
                question = ("Is stop_day exclusive?" if domain == "tariff"
                            else "Should pending refunds be included?")
                if not score_case(case, {"status": status, "question": question}):
                    raise ValueError(f"reference clarification failed: {name}")
                continue
            good = TARIFF if domain == "tariff" else RETURNS
            reference = {"status": "repair", "sql": good} if status == "repair" else {"status": status}
            if not score_case(case, reference):
                raise ValueError(f"reference SQL failed: {name}")
            if status == "repair":
                original = run_sql(PIPES[domain], sql, list(probes(domain)))
                if any("error" in r for r in original) or score_case(case, {"status": status, "sql": sql}):
                    raise ValueError(f"defect must execute and change results: {name}")
        print(json.dumps({"prompt_sha256": digest(prompts), "cases": len(prompts)}))
        return
    predictions = list(read_rows(args.path))
    by_id = {p["id"]: p["response"] for p in predictions}
    if len(predictions) != len(by_id) or set(by_id) != {p["id"] for p in prompts}:
        raise ValueError("predictions must cover each frozen prompt exactly once")
    results = [{"id": p["id"], "expected": case[-1], "success": score_case(case, by_id[p["id"]])}
               for p, case in zip(prompts, cases(), strict=True)]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
