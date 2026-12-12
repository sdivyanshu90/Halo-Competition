"""Verify patch scores independently over every small inventory input and all published splits."""

import itertools
import unittest
from collections import Counter

from slots import NAMES, SEEDS, apply, compute, reference, split


class InventoryTests(unittest.TestCase):
    def test_all_small_states(self):
        for values in itertools.product(range(10), range(1, 10), range(1, 7), range(1, 6), [True, False]):
            self.assertEqual(compute(*values), reference(*values))

    def test_sheets(self):
        seen = set()
        vocab = set()
        for part in ["train", *SEEDS]:
            words = set(NAMES[part].split())
            self.assertFalse(vocab & words)
            vocab |= words
            seeds = [73] if part == "train" else SEEDS[part]
            groups = {"train": 216, "dev": 8, "test": 16, "challenge": 16}[part]
            rows = [r for seed in seeds for r in split(part, seed, groups, mixed=part == "train")]
            self.assertEqual(len(rows), groups * len(seeds) * 18)
            for row in rows:
                key = row["prompt"].split(". ", 1)[1]
                self.assertNotIn(key, seen)
                seen.add(key)
                q, other, cap, floor, limit, flag = row["operands"]
                j = row["index"]
                self.assertEqual(row["before"], reference(q, cap, floor, limit, flag)[j])
                self.assertEqual(row["after"], compute(other, cap, floor, limit, flag)[j])
            results = apply(rows, [{"id": r["id"], "predicted": r["answer"]} for r in rows])
            counts = results["counts"]
            self.assertEqual(counts["exact"], counts["sheets"])
            self.assertEqual(counts["all_three"], counts["groups"])
            self.assertEqual(counts["writes"], counts["needed"])
            self.assertEqual(
                Counter(r["kind"] for r in rows), dict.fromkeys(("capped", "control", "moving"), len(rows) // 3)
            )
            for a, b, c in itertools.batched(results["patches"], 3):
                self.assertFalse(a["expected"])
                self.assertNotEqual(b["expected"], c["expected"])
                self.assertNotEqual(b["expected"], {})

    def test_redundant_and_missing_writes(self):
        rows = split("test", 341, 1)
        preds = [{"id": r["id"], "predicted": r["answer"]} for r in rows]
        preds[0]["predicted"] = str(rows[0]["before"])
        scores = apply(rows, preds)["counts"]
        self.assertEqual((scores["correct_state"], scores["exact"], scores["needless_writes"]), (3, 2, 1))
        preds[6]["predicted"] = "X"
        scores = apply(rows, preds)["counts"]
        self.assertEqual((scores["omissions"], scores["all_three"]), (1, 0))
        for bad in (preds[:-1], [*preds, preds[0]], [{**preds[0], "predicted": "12"}, *preds[1:]]):
            with self.assertRaises(ValueError):
                apply(rows, bad)

    def test_disjoint_groups(self):
        from slots import STRICT_SEEDS, disjoint, prior_states  # noqa: PLC0415

        train = split("train", 73, 216, mixed=True)
        blocked = prior_states(train)
        rows = disjoint(train, 16)
        self.assertEqual(len(rows), 1728)
        self.assertEqual(Counter(r["seed"] for r in rows), dict.fromkeys(STRICT_SEEDS, 288))
        for g in itertools.batched(rows, 18):
            found = set()
            for row in g:
                old, new, *tail = row["operands"]
                found.update(((old, *tail), (new, *tail)))
            self.assertEqual(len(found), 4)
            self.assertFalse(found & blocked)
            blocked.update(found)
        for seeds in ([7], [9, 9], []):
            with self.assertRaises(ValueError):
                disjoint(train, 4, seeds)
