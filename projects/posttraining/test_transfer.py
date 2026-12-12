"""Verify the state transitions in the balanced LoopTutor curriculum."""

import itertools
import re
import unittest
from collections import Counter

from transfer import FIELDS, SEEDS, split


class Recomputations(unittest.TestCase):
    def test_exact_diffs_and_groups(self):
        seen = set()
        for part, n in (("train", 120), ("dev", 24), ("test", 32)):
            for seed in SEEDS[part]:
                rows = split(part, seed, n)
                self.assertEqual(len(rows), n * 3)
                self.assertEqual(Counter(r["direction"] for r in rows), {"up": n * 3 // 2, "down": n * 3 // 2})
                for group in range(n):
                    control, saturated, live = rows[3 * group : 3 * group + 3]
                    self.assertEqual(control["before"], control["after"])
                    self.assertEqual(list(saturated["before"].values())[1:], list(saturated["after"].values())[1:])
                    self.assertTrue(all(live["before"][k] != live["after"][k] for k in live["before"]))
                    self.assertEqual(next(iter(live["before"].values())), next(iter(saturated["before"].values())))
                    self.assertEqual(next(iter(live["after"].values())), next(iter(saturated["after"].values())))
                for r in rows:
                    body = r["prompt"].split(". ", 1)[1]
                    self.assertNotIn(body, seen)
                    seen.add(body)
                    m = re.search(r"min\(\w+\*(\d+),(\d+)\).*?\+(\d+)\.", body)
                    scale, cap, fee = map(int, m.groups())
                    for state in (r["before"], r["after"]):
                        x, y, z = state.values()
                        self.assertEqual(y, min(scale * x, cap))
                        self.assertEqual(z, y + fee)
                    patch = {k: v for k, v in r["after"].items() if r["before"][k] != v}
                    self.assertEqual(r["options"].count(patch), 1)
                    self.assertEqual(r["options"]["ABCD".index(r["answer"])], patch)
                    self.assertEqual(sorted(map(len, r["options"])), [0, 1, 3, 3])

    def test_field_names_are_disjoint(self):
        for first, second in itertools.combinations(FIELDS.values(), 2):
            self.assertTrue(set(first).isdisjoint(second))
