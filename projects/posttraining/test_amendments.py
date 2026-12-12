"""Cross-check the restricted policy compiler and smallest-counterexample claims."""

import itertools
import json
import random
import re
import tempfile
import unittest
from pathlib import Path

from amend_check import apply, first_change, invoice, parse, report, score_panel, truth
from amend_compare import compare, documents, pairs
from amendments import ACTIONS_OUT, OPS, PARSER_TASK, cases, record, training


class Amendments(unittest.TestCase):
    def test_new_policies(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            path = dest / "policies.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in pairs()))
            self.assertEqual(len(documents(path)), 480)
            path.write_text('{"old":"fee","new":"rent"}\n{"new":"fee","old":"fee"}\n')
            docs = documents(path)
            self.assertEqual(len(docs), 2)
            (dest / "cases.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs))
            programs = [
                {"id": doc["id"], "raw": json.dumps(record(3 + idx, "ask", "deny", "<")), "stopped": True}
                for idx, doc in enumerate(docs)
            ]
            outputs = dest / "adapter.jsonl"
            outputs.write_text("".join(json.dumps(p) + "\n" for p in programs))
            a, b = compare(dest, path)
            self.assertEqual(a["status"], "change")
            self.assertEqual(a["witness"], {"drop": 3, "before": "deny", "after": "ask"})
            self.assertEqual(b["status"], "equivalent")
            programs[0]["stopped"] = False
            outputs.write_text("".join(json.dumps(p) + "\n" for p in programs))
            self.assertTrue(all(r["status"] == "unreadable" for r in compare(dest, path)))
            for text in ('{"old":"x"}', '{"old":"x","new":5}', '{"old":"<|end|>","new":"text"}'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    documents(path)

    def test_limits_and_invalid_json(self):
        program = record(100, "pay", "escalate", ">")
        raw = json.dumps(program)
        self.assertEqual(parse(raw), program)
        self.assertEqual(parse("\x60\x60\x60json\n" + raw + "\n\x60\x60\x60"), program)
        self.assertIsNone(parse("\x60\x60\x60json\n" + raw + "\n\x60\x60\x60", fenced=False))
        for tail in ("", "[]", raw + raw, raw + " ignore", '{"test":"<",' + raw[1:]):
            self.assertIsNone(parse(tail))
        for bad in (True, 2.4, -1, 10**10, None, "100"):
            self.assertIsNone(parse(json.dumps(dict(program, limit=bad))))
        for bad in ({"option": 0}, {"test": "="}, {"yes": "unknown"}, {"no": None}):
            self.assertIsNone(parse(json.dumps({**program, **bad})))
        for bad in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                apply(program, bad)
            with self.assertRaises(ValueError):
                invoice(bad)

    def test_complete_finite_domains(self):
        # Every threshold is at most four, so an independent check at 0..6 covers all regions.
        rules = [
            {"limit": n, "test": op, "yes": a, "no": b}
            for n, op, a, b in itertools.product(range(5), OPS, ["pay", "deny"], ["pay", "deny"])
        ]
        for a, b in itertools.product(rules, repeat=2):
            expected = None
            for count in range(7):
                u, v = apply(a, count), apply(b, count)
                if u != v:
                    expected = {"drop": count, "before": u, "after": v}
                    break
            self.assertEqual(first_change(a, b), expected)
            self.assertEqual(truth(a, b), expected)

    def test_bill(self):
        rng = random.Random(731)
        for n in [0, 1, 99, 100, 101, 10**9 + 1] + [rng.randint(0, 100000) for _ in range(1000)]:
            bill = invoice(n)
            count, price = bill["units_before"], bill["unit_price"]
            self.assertGreaterEqual(bill["new_total"], 0)
            self.assertEqual(bill["old_total"], count * price)
            self.assertEqual(bill["new_total"], (count + 1) * price - bill["rebate_at_next_unit"])
            self.assertEqual(bill["old_total"] - bill["new_total"], n)

    def test_condition_classes(self):
        for cut, a, b in itertools.product((17, 28031), ACTIONS_OUT, ACTIONS_OUT):
            if a == b:
                continue
            for op in OPS:
                r = record(cut, a, b, op)
                self.assertEqual([apply(r, d) for d in (0, cut - 1, cut, cut + 1)], [a, a, b, b])
                self.assertIsNone(first_change(r, record(cut, a, b, "<=")))
                self.assertEqual(first_change(r, record(cut + 1, a, b, ">"))["drop"], cut)

    def test_balance_and_overlap(self):
        corpus = training(2304)
        texts = {r["messages"][0]["content"].removeprefix(PARSER_TASK) for r in corpus}
        self.assertEqual(len(texts), 2304)
        unseen = cases("audit", 24)
        self.assertEqual(len(unseen), 1296)
        self.assertEqual(len({r["text"] for r in unseen}), 1296)

        def digits(text):
            return re.sub(r"\d+", "#", text)

        self.assertFalse({digits(r["text"]) for r in unseen} & {digits(s) for s in texts})
        self.assertFalse(
            {r["expected"]["limit"] for r in unseen}
            & {json.loads(r["messages"][1]["content"])["limit"] for r in corpus}
        )
        answers = [r["expected"] for r in unseen]
        counts = report(unseen, answers)["total"]
        self.assertEqual(counts["complete"], 216)
        self.assertEqual(counts["correct_programs"], 1080)
        self.assertEqual(counts["exact_witness"], 648)
        self.assertEqual(counts["correct_equivalence"], 432)
        self.assertEqual(counts["wrong_payment_possible"], 0)
        missing = report(unseen, [None] * len(unseen))["total"]
        self.assertEqual(missing["correct_programs"], 0)
        self.assertEqual(missing["correct_result"], 0)
        self.assertEqual(missing["invalid"], 1296)
        with self.assertRaises(ValueError):
            report(unseen[::-1], answers)
        with self.assertRaises(ValueError):
            report(unseen, answers[:-1])

    def test_getting_the_verdict_by_accident(self):
        group = cases("dev", 1)[:6]
        # A constant program always predicts equality. Neither true negative counts as a faithful comparison.
        constant = {"test": "<", "limit": 0, "yes": "pay", "no": "pay"}
        score = score_panel(group, [constant] * 6)
        self.assertEqual(score["correct_result"], 2)
        self.assertEqual(score["correct_programs"], 0)
        self.assertEqual(score["missed_change"], 3)
        self.assertEqual(score["wrong_payment_possible"], 6)
        self.assertEqual(score_panel(group, [None] * 6)["complete"], 0)
