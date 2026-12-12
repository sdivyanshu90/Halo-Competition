"""Check exact replay and time boundaries independently of the GPU trainer."""

import itertools
import unittest

from bulletins import FIELDS, SEEDS, SWAP_SEEDS, assign, histories, replay, swaps


class CorrectionTests(unittest.TestCase):
    def test_swaps(self):
        seen = set()
        for seed in SWAP_SEEDS:
            for a, b in itertools.batched(swaps(seed, 12), 2):
                dates = []
                winners = []
                for story in (a, b):
                    rows = story["notices"][0]["spans"]
                    dates.append([r["date"] for r in rows])
                    scores = {r["id"]: [int(k == r["answer"]) for k in FIELDS] for r in rows}
                    self.assertFalse(seen.intersection(scores))
                    seen.update(scores)
                    preds = replay(story, scores)
                    self.assertEqual(preds, [q["winner"] for q in story["queries"]])
                    winners.append(preds)
                self.assertEqual(dates[0], dates[1])
                self.assertEqual([a != b for a, b in zip(*winners, strict=True)], [True] * 3 + [False] * 3)

    def test_role_assignment(self):
        seen = set()
        for part, seeds in SEEDS.items():
            for seed in seeds:
                for story in histories(part, seed, 128 if part == "train" else 12):
                    scores = {}
                    for notice in story["notices"]:
                        self.assertEqual(len(set(notice["events"])), 3)
                        for span in notice["spans"]:
                            self.assertNotIn(span["id"], seen)
                            seen.add(span["id"])
                            self.assertEqual(span["prompt"].count("["), 1)
                            self.assertIn("[" + span["date"] + "]", span["prompt"])
                            scores[span["id"]] = [int(a == span["answer"]) for a in FIELDS]
                        self.assertEqual(assign(notice, scores), notice["events"])
                    answers = replay(story, scores)
                    self.assertEqual(answers, [q["winner"] for q in story["queries"]])
                    self.assertNotEqual(answers[0], answers[1])
                    self.assertNotEqual(answers[2], answers[3])
                    self.assertIsNone(answers[5])

    def test_noisy_scores(self):
        doc = {"spans": [{"id": i, "date": i} for i in range(4)]}
        for order in itertools.permutations(range(4)):
            values = {i: [0.7 * (j == 0) + int(j == order.index(i)) for j in range(4)] for i in range(4)}
            self.assertEqual(assign(doc, values), list(order[:3]))
