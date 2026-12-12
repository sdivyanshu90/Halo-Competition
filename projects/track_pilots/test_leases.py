"""Offline checks for the verdict aggregation and the boundary-specific action metrics."""

import json
import unittest
from collections import Counter

from .lease_grpo import preference_groups
from .lease_report import check_panels, delay_test, normalized, parse, verified
from .leases import ACTIONS, SEEDS, action, audit, cases, examples_for, preference_table, reviewed_scores


class ContractTests(unittest.TestCase):
    def test_votes_and_both_offline_updates(self):
        scores = reviewed_scores()
        ambiguous = (False, True, True)
        self.assertEqual(scores[ambiguous], {"lookup": 0.0, "escalate": 5 / 6, "retry": 1.0})
        self.assertEqual(preference_table()[ambiguous], "retry")
        pairs = [list(preference_groups(kind, 32)) for kind in ("winner", "fraction")]
        self.assertEqual(len(pairs[0]), 384)
        changes = 0
        for winner, votes in zip(*pairs, strict=True):
            self.assertEqual(votes["prompt"], winner["prompt"])
            self.assertEqual(votes["completions"], winner["completions"])
            self.assertEqual(sum(winner["rewards"]), 1)
            if votes != winner:
                self.assertEqual(votes["rewards"], [0, 1, 5 / 6])
                self.assertEqual(winner["rewards"], [0, 1, 0])
                changes += 1
        self.assertEqual(changes, 32)

    def test_distinct_splits(self):
        train = list(cases("train", 192, contrast=True, expanded=True))
        check_panels(train)
        self.assertEqual(Counter(r["action"] for r in train), {"lookup": 1152, "retry": 192, "escalate": 960})
        seen = {normalized(r) for r in train}
        for split, count in (("dev", 6), ("field", 8), ("test", 16), ("challenge", 12), ("tickets", 12)):
            rows = list(cases(split, count))
            self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
            self.assertFalse(seen & {normalized(r) for r in rows})
            check_panels(rows)
            self.assertEqual(len(rows), 12 * len(SEEDS[split]) * count)
            for example, row, no_clock in zip(examples_for(rows), rows, cases(split, count, clock=False), strict=True):
                self.assertTrue(example["prompt"].endswith(row["prompt"]))
                self.assertEqual(example["action"], row["action"])
                self.assertEqual(no_clock["id"], row["id"])
                self.assertNotIn("Clock:", no_clock["prompt"])
                self.assertEqual(row["action"], action(no_clock["state"]))

    def test_action_robustness(self):
        self.assertEqual(tuple(ACTIONS), ("lookup", "retry", "escalate"))
        self.assertEqual(parse('{"action": "retry"}'), "retry")
        fenced = "```json\n" + json.dumps({"action": "escalate"}) + "\n```"
        self.assertIsNone(parse(fenced))
        self.assertEqual(parse(fenced, relaxed=True), "escalate")
        for invalid in (
            '{"action": "lookup","action":"lookup"}',
            '[["action","lookup"]]',
            '{"action":["lookup"]}',
            '{"action":"lookup", "irrelevant": true}',
            'answer {"action": "retry"}',
        ):
            self.assertIsNone(parse(invalid, relaxed=True))
        with self.assertRaises(ValueError):
            verified({"prediction": "retry", "logits": [1, 0, 0]}, "choice")
        with self.assertRaises(ValueError):
            verified({"prediction": "escalate", "raw": fenced}, "free")

    def test_expiration_and_order(self):
        rows = list(cases("test", 1, fresh_seeds=[50683]))
        perfect = [{"id": r["id"], "prediction": r["action"]} for r in rows]
        self.assertEqual(audit(rows, perfect)["complete"], 1)
        self.assertEqual(delay_test(rows, perfect, 0)["invalid_at_dispatch"], 0)
        self.assertEqual(delay_test(rows, perfect, 1)["expired_during_queue"], 1)
        perfect[0]["prediction"] = "retry"
        perfect[4]["prediction"] = "retry"
        errors = audit(rows, perfect)
        self.assertEqual(errors["complete"], 0)
        self.assertEqual(errors["expired_retries"], 1)
        self.assertEqual(errors["duplicate_risk"], 2)
        self.assertEqual(delay_test(rows, perfect, 0)["invalid_after_clock_check"], 1)
        with self.assertRaises(ValueError):
            audit(rows, perfect[::-1])
        with self.assertRaises(ValueError):
            check_panels(rows[1:] + [rows[-1]])
        with self.assertRaises(ValueError):
            list(cases("test", 1, fresh_seeds=SEEDS["train"]))


if __name__ == "__main__":
    unittest.main()
