"""Checks for migration semantics, score isolation and completeness."""

import hashlib
import json
import unittest
from itertools import product

from .migration_audit import additional, behavior, signatures
from .migration_check import (
    clarification_first,
    decide,
    execute,
    fixtures,
    parse,
    probes,
    reference,
    report,
    score,
    validate,
)
from .migration_retrieval import retrieval
from .migrations import (
    DIMENSIONS,
    by_version,
    correlated,
    demonstrations,
    evaluation,
    expected,
    generate,
    proposal_target,
    sql,
    staged,
)


class MigrationChecks(unittest.TestCase):
    def setUp(self):
        self.rows = list(generate("transfer", 1))[:6]
        self.first = self.rows[0]
        self.cols = self.first["columns"]
        self.dbs = list(fixtures(self.first["group"]))

    def test_counterfactual_panel(self):
        rows = self.rows
        self.assertEqual(len({r["prompt"] for r in rows}), 6)
        self.assertEqual(len({r["prompt"].split("Contract: ")[0] for r in rows}), 1)
        self.assertEqual(len({r["deployed"] for r in rows}), 1)
        self.assertEqual(validate(rows), {"no_change": 1, "repair": 4, "needs_clarification": 1})
        self.assertEqual([r["stratum"] for r in rows], ["clean", "1-edit", "1-edit", "2-edit", "3-edit", "missing"])
        self.assertFalse({r["id"] for r in rows} & {r["id"] for r in generate("train", 8)})
        first = list(generate("dev", 1, seeds=[12345]))
        self.assertEqual(first, list(generate("dev", 1, seeds=[12345])))
        for seeds in ([], [73], [7123, 7123]):
            with self.assertRaises(ValueError):
                list(generate("transfer", 1, seeds=seeds))

    def test_enrichment_is_training_only(self):
        modes = {"mixed": True, "propose": True, "varied": True}
        for name in ("dev", "notice", "audit", "release"):
            self.assertEqual(evaluation(name, 2, **modes), evaluation(name, 2, enriched=True, **modes))
        bank = list(generate("train", 42, enriched=True, **modes))
        self.assertEqual(len({r["id"] for r in bank}), 252)
        self.assertEqual({"Deployed query:" in r["prompt"] for r in bank}, {True, False})
        self.assertEqual(len({r["group"] for r in bank}), 42)
        self.assertTrue(all(r["prompt"].count("Contract: ") == 1 for r in bank))
        for i in range(0, len(bank), 6):
            group = bank[i : i + 6]
            self.assertEqual(len({r["prompt"].split("Contract: ")[0] for r in group}), 1)
            self.assertEqual(sum(None in r["after"] for r in group), 1)
        self.assertEqual(validate(bank[:18])["repair"], 12)

    def test_fixed_demonstrations(self):
        turns = demonstrations()
        self.assertEqual([t["role"] for t in turns], ["user", "assistant"] * 3)
        self.assertEqual(
            [hashlib.sha256(t["content"].encode()).hexdigest()[:12] for t in turns[::2]],
            ["713a5dcbb2ee", "5e7048e2034a", "52de44741957"],
        )
        self.assertEqual(demonstrations(256), turns)
        self.assertNotEqual(demonstrations(384), turns)

    def test_distinguishable_contracts_and_alternate_queries(self):
        outputs = set()
        for state in product((False, True), repeat=5):
            truth = tuple(tuple(reference(d, state)) for d in self.dbs)
            outputs.add(truth)
            for alt in (False, True):
                query = sql(self.cols, state, alternative=alt)
                actual = tuple(tuple(execute(self.cols, query, d)) for d in self.dbs)
                self.assertEqual(truth, actual)
        self.assertEqual(len(outputs), 32)

    def test_revision_before_eligibility_and_null(self):
        data = (
            [(1, 7, 100, 3), (2, 7, -1, 1), (3, 9, 60, 2)],
            [(1, 9, 2, 10, 0), (1, 9, 1, 25, 1), (1, 8, 2, 3, 1), (2, 9, 1, None, 1)],
        )
        for state, truth in [
            ((True, True, True, False, True), [(7, 302)]),
            ((True, True, False, True, False), [(7, 96), (9, 60)]),
            ((False, True, True, False, True), [(7, 327)]),
            ((True, False, True, False, True), [(7, 312)]),
        ]:
            self.assertEqual(reference(data, state), truth)
            self.assertEqual(execute(self.cols, sql(self.cols, state), data), truth)

    def test_no_credit_for_copying_or_rewriting_clean(self):
        reply = json.dumps({"status": "repair", "sql": self.first["deployed"]})
        for row in self.rows:
            result = score(row, reply)
            self.assertFalse(result["exact"])
            self.assertEqual(result["checked"], 6)
            self.assertFalse(result["invalid_sql"])
        ambiguous = self.rows[-1]
        for field in DIMENSIONS:
            test = score(ambiguous, json.dumps({"status": "needs_clarification", "field": field}))
            self.assertEqual(test["exact"], field == expected(ambiguous)["field"])

    def test_parse_and_denied_operations(self):
        bad = (
            '{"status":"repair","sql":2}',
            '{"status":"needs_clarification"}',
            '{"status":"no_change","sql":""}',
            '{"status":"no_change","status":"repair"}',
            '{"status":"needs_clarification","field":"other"}',
            "null",
            "wrong",
            None,
        )
        for s in bad:
            self.assertIsNone(parse(s))
        for query in (
            "DELETE FROM " + self.cols[0],
            "SELECT * FROM sqlite_schema",
            "PRAGMA user_version",
            "SELECT 1; SELECT 2",
            "SELECT 1",
            "SELECT random()",
            self.first["deployed"] + "; SELECT 1",
            "SELECT 1 AS " + self.cols[2] + ", NULL AS total",
            " " * 8001,
        ):
            self.assertIsNone(execute(self.cols, query, self.dbs[2]))
        repair = self.rows[2]
        q = sql(self.cols, repair["after"], alternative=True)
        result = score(repair, q)
        self.assertTrue(result["exact"])
        self.assertFalse(result["strict"])
        self.assertTrue(score(repair, json.dumps({"status": "repair", "sql": q}))["strict"])

    def test_clarification_first_does_not_read_a_key(self):
        ask = '{"status":"needs_clarification","field":"direction"}'
        sql_answer = '{"status":"query","sql":"SELECT 1"}'
        first = [{"id": i, "raw": r} for i, r in enumerate([ask, sql_answer, "invalid", ""])]
        three = [{"id": i, "raw": r} for i, r in enumerate([sql_answer, ask, sql_answer, "invalid"])]
        chosen = clarification_first(first, three)
        self.assertEqual(chosen, [first[0], *three[1:]])
        for broken in (three[:-1], three[::-1]):
            with self.assertRaises(ValueError):
                clarification_first(first, broken)

    def test_schema_normalized_retrieval(self):
        bank = list(generate("train", 3, mixed=True, propose=True, varied=True))
        rows = bank[:6]
        summary = retrieval(bank, rows)
        self.assertEqual(summary["collisions"]["identical_normalized_contract"], 6)
        self.assertEqual(summary["scores"]["total"]["exact"], 6)
        renamed = list(generate("bulletin", 1, mixed=True, propose=True))[:6]
        summary = retrieval(bank, renamed)
        self.assertEqual(summary["collisions"]["identical_user_turn"], 0)
        self.assertEqual(summary["scores"]["total"]["invalid_sql"], 0)

    def test_reject_bad_alignment(self):
        good = [{"id": r["id"], "raw": json.dumps(expected(r))} for r in self.rows]
        scores = report(self.rows, good)["scores"]["total"]
        self.assertEqual((scores["exact"], scores["strict"], scores["all_six"]), (6, 6, 1))
        for bad in (good[::-1], good[:-1], good + [good[0]], [good[0]] * 6):
            with self.assertRaises(ValueError):
                report(self.rows, bad)
        with self.assertRaises(ValueError):
            report(self.rows[:-1], good[:-1])

    def test_notice_five_sentences_and_correlated_report(self):
        for state in product((False, True), repeat=len(DIMENSIONS)):
            for ledger in self.dbs:
                query = correlated(self.cols, state)
                self.assertEqual(execute(self.cols, query, ledger), reference(ledger, state))
        notices = list(generate("notice", 5, mixed=True, propose=True))
        self.assertEqual(len(notices), 90)
        self.assertEqual(validate(notices), {"repair": 60, "no_change": 15, "needs_clarification": 15})
        for row in notices:
            message = row["prompt"].split("Contract: ")[1].splitlines()[0]
            self.assertEqual(message.count("."), 5)
            self.assertIn("SELECT SUM(e.", row["deployed"])

    def test_unseen_layouts_and_fresh_seeds(self):
        for state in product((False, True), repeat=len(DIMENSIONS)):
            for ledger in self.dbs:
                for builder in (staged, by_version):
                    query = builder(self.cols, state)
                    self.assertEqual(execute(self.cols, query, ledger), reference(ledger, state))
        recipe = {"mixed": True, "propose": True}
        suite = evaluation("audit", 4, **recipe)
        self.assertEqual(len(suite), 144)
        self.assertEqual(validate(suite), {"no_change": 24, "repair": 96, "needs_clarification": 24})
        training = list(generate("train", 8, varied=True, **recipe))
        self.assertEqual(validate(training)["repair"], 32)
        self.assertTrue({r["id"] for r in suite}.isdisjoint(r["id"] for r in training))
        with self.assertRaises(ValueError):
            evaluation("audit", 4, seeds=[9891])
        new = evaluation("bulletin", 1, seeds=[9891])
        self.assertEqual(len(new), 6)
        self.assertFalse({r["group"] for r in new} & {r["group"] for r in suite})

    def test_release_split_and_contract_coverage(self):
        release = evaluation("release", 8, mixed=True, propose=True)
        self.assertEqual(validate(release), {"no_change": 48, "repair": 192, "needs_clarification": 48})
        self.assertEqual({r["part"] for r in release}, {"brief", "handover"})
        self.assertEqual({expected(r)["field"] for r in release if None in r["after"]}, set(DIMENSIONS))
        for i in range(0, len(release), 6):
            variants = release[i : i + 6]
            self.assertEqual({r["prompt"].split("Contract: ")[1].splitlines()[0].count(".") for r in variants}, {5})
            self.assertEqual(len({r["deployed"] for r in variants}), 1)
            self.assertEqual(len(signatures(list(fixtures(variants[0]["group"])))), 32)
        before = evaluation("audit", 8, mixed=True, propose=True)
        self.assertFalse({r["group"] for r in before} & {r["group"] for r in release})

    def test_keeping_legacy_sql_out_of_the_input(self):
        examples = list(generate("notice", 2, mixed=True, propose=True))
        blind = list(generate("notice", 2, mixed=True, propose=True, blind=True))
        for shown, hidden in zip(examples, blind, strict=True):
            self.assertNotIn("Deployed query:", hidden["prompt"])
            self.assertNotIn(hidden["deployed"], hidden["prompt"])
            self.assertNotEqual(shown["id"], hidden["id"])
            self.assertEqual(shown["prompt"].replace(f"Deployed query: {shown['deployed']}\n", ""), hidden["prompt"])
            self.assertEqual(expected(shown), expected(hidden))
            self.assertTrue(score(hidden, json.dumps(proposal_target(hidden)))["exact"])
        with self.assertRaises(ValueError):
            list(generate("test", 1, blind=True))

    def test_public_comparison_and_hidden_scoring(self):
        self.assertEqual(len(signatures(list(probes()))), 32)
        public_facts = {r[0] for facts, _ in probes() for r in facts}
        for facts, _ in additional("sample"):
            self.assertFalse({r[0] for r in facts} & public_facts)
        panel = list(generate("transfer", 1, mixed=True, propose=True))[:6]
        results = []
        for row in panel:
            raw = json.dumps(proposal_target(row))
            decision = decide(row["columns"], row["deployed"], raw)
            self.assertEqual(decision, expected(row))
            self.assertTrue(score(row, raw)["strict"])
            results.append({"id": row["id"], "raw": raw})
        details = behavior(panel, results)["behavior"]
        self.assertEqual(details["all_eighteen_correct"], 4)
        self.assertEqual(details["unchanged_correct_new_text"], 1)
        self.assertIsNone(decide(self.cols, self.first["deployed"], '{"status":"no_change"}'))
        invalid = json.dumps({"status": "query", "sql": "SELECT 1"})
        self.assertEqual(decide(self.cols, self.first["deployed"], invalid)["status"], "invalid_query")
        self.assertFalse(score(panel[0], invalid)["exact"])

    def test_relaxed_parse_preserves_the_statement(self):
        reply = '{"status":"query","sql":"SELECT\n 1"}'
        block = "\x60\x60\x60json\n" + reply + "\n\x60\x60\x60"
        self.assertEqual(parse("One answer. " + block + "\nComment", propose=True)["sql"], "SELECT\n 1")
        self.assertIsNone(parse(block + block, propose=True))
        self.assertIsNone(parse(block + "{}", propose=True))
        self.assertIsNone(parse(reply, relaxed=False, propose=True))
        self.assertIsNone(parse(reply[:-3], propose=True))
        info = '{"status":"query","sql":"SELECT 1","status":{"rule":"all"}}'
        self.assertEqual(parse(info, propose=True)["sql"], "SELECT 1")
        self.assertIsNone(parse(info, propose=True, relaxed=False))
        self.assertIsNone(parse('{"status":"query","status":"no_change","sql":"SELECT 1"}', propose=True))
        self.assertIsNone(parse('{"status":"query","sql":"SELECT 1","sql":"SELECT 2"}', propose=True))


if __name__ == "__main__":
    unittest.main()
