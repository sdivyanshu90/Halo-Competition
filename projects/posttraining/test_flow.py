"""Independent checks of graph generation, contact extraction and proof accounting."""

import unittest
from collections import Counter

from flow import SEEDS, certificate, check_fresh, edges, maps, split, verify
from flow_report import assess, report


def closure(contacts, labels):
    # Compute transitive closure independently of certificate construction.
    reach = {(u, u) for edge in contacts for u in edge}
    for (a, b), d in zip(contacts, labels, strict=True):
        if d in "AC":
            reach.add((a, b))
        if d in "BC":
            reach.add((b, a))
    for k in sorted({u for edge in contacts for u in edge}):
        reach.update({(a, b) for a, t in reach for v, b in reach if t == v == k})
    return ("S", "T") in reach


class DirectedCases(unittest.TestCase):
    def test_fresh_seeds(self):
        for bad in ([], [73, 94], [9, 9], SEEDS["paired"]):
            with self.assertRaises(ValueError):
                check_fresh(bad)
        rows = split("challenge", 81727, 8)
        outputs = [{"id": r["id"], "expected": r["answer"], "predicted": r["answer"]} for r in rows]
        record = {
            "base": outputs,
            "adapter": outputs,
            "control": "normal",
            "split": "challenge",
            "fresh_seeds": [81727],
            "worlds": 8,
        }
        self.assertEqual(report(record, controls=False)["base"]["counts"]["valid"], 16)
        with self.assertRaises(ValueError):
            report({**record, "base": outputs[:-1]}, controls=False)

    def test_certificates(self):
        links = {("S", "G"), ("G", "T"), ("S", "U1")}
        cut = certificate(links)
        self.assertEqual(cut, {"cut": ["S", "U1"]})
        self.assertTrue(verify(cut, links))
        self.assertFalse(verify({"path": ["S", "G", "T"]}, links))
        self.assertFalse(verify({"path": ["S", "T"]}, links))
        self.assertFalse(verify({"cut": ["S"]}, links))
        self.assertFalse(verify(cut, links | {("U1", "T")}))

    def test_frozen_splits(self):
        seen = {r["images"][0].tobytes() for r in split("train", 73, 768)}
        self.assertEqual(len(seen), 768)
        for part in ("dev", "field", "test", "challenge"):
            for seed in SEEDS[part]:
                graphs = list(maps(part, seed, 8))
                counts = Counter()
                predictions = {}
                for g in graphs:
                    a, b = g["views"]
                    self.assertEqual(Counter(a["labels"]), Counter(b["labels"]))
                    self.assertEqual(sum(x != y for x, y in zip(a["refs"], b["refs"], strict=True)), 2)
                    for row in g["cases"]:
                        data = row["images"][0].tobytes()
                        self.assertNotIn(data, seen)
                        seen.add(data)
                        predictions[row["id"]] = row["answer"]
                    for v in g["views"]:
                        truth = closure(g["contacts"], v["labels"])
                        links = edges(g["contacts"], v["labels"])
                        cert = certificate(links)
                        self.assertTrue(verify(cert, links))
                        self.assertEqual("path" in cert, truth)
                        counts[truth] += 1
                self.assertEqual(counts, {False: 8, True: 8})
                result = assess(graphs, predictions)["counts"]
                self.assertEqual((result["valid"], result["both_valid"], result["kind_both_valid"]), (16, 8, 1))
