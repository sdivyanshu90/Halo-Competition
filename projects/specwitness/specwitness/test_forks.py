"""CPU checks for candidate equivalence, paired specifications and scoring boundaries."""

import copy
import json
import unittest

from .fork_report import domain_of, inspect, issued, judge, literal, oracle, parse, program, summary
from .forks import panels, question, target


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(panels("dev", 2))
        self.out = [{"id": r["id"], "raw": json.dumps(target(r))} for r in self.rows]

    def test_policy_counterfactuals_and_observability(self):
        for i in range(0, len(self.rows), 4):
            panel = self.rows[i : i + 4]
            for k in ("fields", "candidate_code", "old_policy", "original_code", "requests", "letters", "outputs"):
                self.assertTrue(all(x[k] == panel[0][k] for x in panel))
            self.assertEqual(len({question(r) for r in panel}), 4)
            self.assertEqual(len({question(r, omit=True) for r in panel}), 1)
            self.assertEqual(len({question(r, previous=True) for r in panel}), 1)
            self.assertEqual(len({tuple(target(r)) for r in panel}), 4)
            self.assertEqual(len({tuple(literal(r)) for r in panel}), 1)
            self.assertEqual(sum(not inspect(r)[0] for r in panel), 1)
            for r in panel:
                hidden = {"after", "before", "seed", "group", "part", "id", "op", "high"}
                public = {k: v for k, v in r.items() if k not in hidden}
                claims = issued(public, json.dumps(target(r)))
                for c in claims:
                    self.assertEqual(c["claim"], oracle(r, c["inputs"]))
                    self.assertEqual(c["actual"], program(r, "alternative_code")(c["inputs"]))

    def test_rejected_incomplete_or_invalid_reply(self):
        ex = self.rows[0]
        faults = inspect(ex)[0]
        for raw in (None, "", "[]", "{}", '["A", "A"]', '["A","B",3]', '["A","B","CD"]', '["A","B","C","D"]'):
            self.assertIsNone(parse(raw))
            result = judge(ex, raw, faults)
            self.assertEqual(result["invalid"], 1)
            self.assertEqual(result["clean_verdicts"], 0)
        self.assertEqual(parse('```json\n["B","C","A"]\n```'), list("BCA"))
        with self.assertRaises(ValueError):
            summary(self.rows, self.out[::-1])
        with self.assertRaises(ValueError):
            summary(self.rows, self.out[:-1])
        for invalid in (self.rows[0]["requests"][0], {"bad": True}):
            duplicate = copy.deepcopy(ex)
            duplicate["requests"][1] = invalid
            with self.assertRaises(ValueError):
                issued(duplicate, self.out[0]["raw"])

    def test_mixed_alarms_fail_even_with_real_witness(self):
        for row in self.rows:
            faults = inspect(row)[0]
            truth = target(row)
            same = [i for i, r in enumerate(issued(row, json.dumps(truth))) if not r["report"]]
            self.assertTrue(same)
            bad = list(truth)
            bad[same[0]] = next(c for c in "ABCD" if c != bad[same[0]])
            result = judge(row, json.dumps(bad), faults)
            self.assertEqual(result["false_reports"], 1)
            self.assertEqual(result["clean_verdicts"], 0)
            self.assertEqual(result["detected"], bool(faults))
            self.assertEqual(result["false_accusations"], not faults)

    def test_privileged_assertions_and_permutation(self):
        scores = summary(self.rows, self.out, baselines=True)
        self.assertEqual(scores["clean_verdicts"], len(self.rows))
        self.assertEqual(scores["covered"], scores["faults"])
        self.assertEqual(scores["all_four"], len(self.rows) // 4)
        for row in self.rows:
            alt = {**row, "requests": row["requests"][::-1]}
            self.assertEqual(target(alt), target(row)[::-1])
            self.assertEqual(len(list(domain_of(row))), 108)
            self.assertEqual(inspect(row), inspect(alt))

    def test_seeds_and_split(self):
        with self.assertRaises(ValueError):
            list(panels("dev", 1, seeds=[73]))
        training = list(panels("train", 16))
        self.assertEqual(len({question(t) for t in training}), 64)
        self.assertFalse({question(t) for t in training} & {question(t) for t in self.rows})
        self.assertFalse({v for t in training for v in t["fields"]} & {v for t in self.rows for v in t["fields"]})


if __name__ == "__main__":
    unittest.main()
