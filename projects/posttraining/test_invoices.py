"""Verify the invoice arithmetic independently of the model and the gold labels."""

import operator
import re
import unittest
from collections import Counter, defaultdict

import actions
import audit_invoices
import contrast
import invoices
import polarity
import probes


class CounterProofProtocol(unittest.TestCase):
    def test_splits_and_comparisons(self):
        seen = set()
        seen_clauses = set()
        for split, count in (("train", 144), ("dev", 12), ("test", 36), ("challenge", 12)):
            rows = [r for seed in invoices.SEEDS[split] for r in invoices.split(split, seed, count)]
            inputs = {r["prompt"].split(". ", 1)[1] for r in rows}
            self.assertEqual(len(inputs), len(rows))
            self.assertTrue(seen.isdisjoint(inputs))
            seen.update(inputs)
            clauses = {re.sub(r"\d+", "K", r["clause"]) for r in rows}
            self.assertTrue(seen_clauses.isdisjoint(clauses))
            seen_clauses.update(clauses)
            for row in rows:
                rate, discount, qty, old, q, new, end, drop = map(int, re.findall(r"\d+", row["trace"]))
                self.assertEqual((qty - 1, qty), (q, end))
                self.assertEqual((q * rate, end * rate - discount, old - new), (old, new, drop))
                self.assertEqual(drop, row["drop"])
                check = {"A": operator.le, "B": operator.lt, "C": operator.ge, "D": operator.gt}
                for label, compare in check.items():
                    verdict = "N" if compare(drop, row["limit"]) else "Y"
                    self.assertEqual(invoices.decision({"drop": drop, "limit": row["limit"]}, label), verdict)
                    if label == row["answer"]:
                        self.assertEqual(row["decision"], verdict)

    def test_balanced_margins(self):
        for name, count in (("train", 144), ("dev", 12), ("test", 36), ("challenge", 12)):
            for seed in invoices.SEEDS[name]:
                rows = invoices.split(name, seed, count)
                by_group = defaultdict(list)
                for r in rows:
                    by_group[r["group"]].append(r)
                for block in by_group.values():
                    self.assertEqual(len(block), 4)
                    for column in ("trace", "clause"):
                        self.assertEqual(len({r[column] for r in block}), 2)
                        self.assertTrue(
                            all(n == 1 for n in Counter((r[column], r["decision"]) for r in block).values())
                        )
                self.assertEqual(Counter(r["answer"] for r in rows), dict.fromkeys("ABCD", count))

    def test_contrast_and_probes(self):
        raw = contrast.split("train", 73, 576)
        self.assertEqual(len(raw), 2304)
        train = probes.questions(raw)
        self.assertEqual(Counter(r["answer"] for r in train), {"Y": 882, "N": 882})
        seen = {r["id"] for r in train}
        for key, count in (("dev", 12), ("test", 36)):
            cases = [r for seed in polarity.SEEDS[key] for r in polarity.split(key, seed, count)]
            items = probes.questions(cases)
            self.assertTrue(seen.isdisjoint(r["id"] for r in items))
            seen.update(r["id"] for r in items)
            perfect = [{"id": r["id"], "predicted": r["answer"]} for r in items]
            results = probes.decode(cases, perfect)
            self.assertTrue(all(r["choice_expected"] == r["choice_predicted"] for r in results))
            self.assertTrue(all(r["expected"] == r["predicted"] for r in results))
            changed = [dict(r, answer="?", decision="?") for r in cases]
            self.assertEqual(
                [r["predicted"] for r in results], [r["predicted"] for r in probes.decode(changed, perfect)]
            )

    def test_opposite_actions_share_a_condition(self):
        examples = audit_invoices.cases("actions")
        self.assertEqual(len(examples), 576)
        questions = actions.questions(examples)
        self.assertEqual(len(questions), 288)
        self.assertEqual(Counter(q["answer"] for q in questions), dict.fromkeys("ABCD", 72))
        train = invoices.split("train", 73, 144)
        others = train + [case for name in audit_invoices.SUITES for case in audit_invoices.cases(name)]
        previous = {re.sub(r"\d+", "K", r["clause"]) for r in others}
        for r in examples:
            condition, inverted = actions.decompose(r["clause"])
            self.assertNotIn(re.sub(r"\d+", "K", condition), previous)
            self.assertEqual(inverted, ", reject the invoice." in r["clause"])
        correct = [{"id": r["id"], "predicted": r["answer"]} for r in questions]
        results = actions.decode(examples, correct)
        self.assertEqual(audit_invoices.score(examples, results)["complete_groups"], 144)
        changed = [dict(r, answer="?", decision="?", upper=None, inclusive=None) for r in examples]
        frozen = [{"id": r["id"], "predicted": "B"} for r in questions]
        before = actions.decode(examples, frozen)
        after = actions.decode(changed, frozen)
        self.assertEqual([r["predicted"] for r in before], [r["predicted"] for r in after])
        for a, b in zip(before[::2], before[1::2], strict=True):
            self.assertNotEqual(a["predicted"], b["predicted"])
        for bad in ("Reject large decreases.", "If x, accept the invoice. Otherwise accept it."):
            with self.assertRaises(ValueError):
                actions.decompose(bad)

    def test_audit_rejects_missing_and_inconsistent_decisions(self):
        rows = invoices.split("test", 40111, 1)
        perfect = [
            {
                "seed": r["seed"],
                "group": r["group"],
                "id": r["id"],
                "choice_expected": r["answer"],
                "choice_predicted": r["answer"],
                "expected": r["decision"],
                "predicted": r["decision"],
            }
            for r in rows
        ]
        self.assertEqual(audit_invoices.score(rows, perfect)["complete_groups"], 1)
        with self.assertRaises(ValueError):
            audit_invoices.score(rows, perfect[1:])
        with self.assertRaises(ValueError):
            audit_invoices.score(rows, perfect[:3] + [perfect[0]])
        with self.assertRaises(ValueError):
            audit_invoices.score(rows, [dict(perfect[0], predicted="?"), *perfect[1:]])
