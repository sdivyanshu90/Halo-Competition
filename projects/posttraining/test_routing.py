"""Check control balance, distinct wording, action reversal and executed policy labels."""

import unittest
from collections import Counter

from routing import FORMS, SEEDS, decode, questions, split


class PaymentRouting(unittest.TestCase):
    def test_full_cross(self):
        seen = set()
        for part, seeds in SEEDS.items():
            if part == "audit":
                continue
            if part != "train":
                self.assertTrue(set(FORMS["train"]).isdisjoint(FORMS[part]))
            invoices = [r for seed in seeds for r in split(part, seed, 480 if part == "train" else 24)]
            tasks = questions(invoices)
            self.assertEqual(len(tasks), len(invoices))
            self.assertEqual(len({r["id"] for r in invoices}), len(invoices))
            self.assertFalse(seen.intersection(r["id"] for r in tasks))
            seen.update(r["id"] for r in tasks)
            self.assertEqual(Counter(r["answer"] for r in tasks), dict.fromkeys("ABCD", len(tasks) // 4))
            outcomes = decode(invoices, [dict(r, predicted=r["answer"]) for r in tasks])
            self.assertTrue(all(r["predicted"] == r["expected"] for r in outcomes))
            for i in range(0, len(invoices), 6):
                first, second = invoices[i : i + 3], invoices[i + 3 : i + 6]
                self.assertLess(first[0]["drop"], first[0]["limit"])
                self.assertEqual(first[1]["drop"], first[1]["limit"])
                self.assertGreater(first[2]["drop"], first[2]["limit"])
                for a, b in zip(first, second, strict=True):
                    self.assertEqual(a["before"] - a["after"], a["drop"])
                    self.assertEqual((a["before"], a["after"]), (b["before"], b["after"]))
                    self.assertEqual(sorted(a["clause"]), sorted(b["clause"]))
                    self.assertNotEqual(a["answer"], b["answer"])

    def test_missing_output(self):
        rows = split("dev", SEEDS["dev"][0], 1)
        with self.assertRaises(ValueError):
            decode(rows, [])

    def test_joint_split(self):
        combined = [r for seed in SEEDS["audit"] for r in split("audit", seed, 24)]
        separate = [
            row for part in ("test", "challenge", "field") for seed in SEEDS[part] for row in split(part, seed, 24)
        ]
        self.assertEqual(combined, separate)
        self.assertEqual(len(questions(combined)), 1296)
        self.assertEqual(len({row["id"] for row in combined}), 1296)
        with self.assertRaises(ValueError):
            split("audit", 100, 24)

    def test_report_replays_raw_scores(self):
        from routing_report import report  # noqa: PLC0415

        rows = split("field", 874509, 24)
        raw = [
            {"id": r["id"], "predicted": r["answer"], "expected": r["answer"], "choice_probability": 1.0}
            for r in questions(rows)
        ]
        outcomes = decode(rows, raw)
        record = {
            "suite": "routing",
            "split": "field",
            "worlds": 24,
            "fresh_seeds": [874509],
            "probes": {"base": raw, "adapter": raw},
            "base": outcomes,
            "adapter": outcomes,
        }
        scores = report(record)["total"]["adapter"]
        self.assertEqual(scores["complete"], 24)
        self.assertEqual(scores["correct"], 144)
        self.assertEqual(scores["retained_correct"], 144)
        self.assertEqual(scores["incorrect_payment"], 0)
        raw[0]["predicted"] = "B"
        with self.assertRaises(ValueError):
            report(record)

    def test_control_has_only_training_examples(self):
        from routing import few_shot  # noqa: PLC0415

        train = questions(split("train", 73, 360))
        probes = questions(split("field", 8124, 1))
        expected = {r["prompt"].split(". ", 1)[1] + " " + r["answer"] for r in train}
        for r, q in zip(few_shot(train, probes), probes, strict=True):
            demos, text = r["prompt"].split("New question:\n")
            self.assertEqual(text, q["prompt"].split(". ", 1)[1])
            contents = demos.split("Examples:\n")[1].strip()
            for _ in range(4):
                example = next(item for item in expected if contents.startswith(item))
                contents = contents[len(example) :].strip()
            self.assertFalse(contents)
