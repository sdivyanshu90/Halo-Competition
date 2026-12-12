"""Invariant checks for the supplementary coverage study."""

import json
import unittest

from .coverage_check import review, sentence_lookup, tally, variants
from .coverage_probe import across, cohort, paired_inputs, prompts, repeat, rotations
from .forks import CODES, panels, question, target


class CoverageTest(unittest.TestCase):
    def test_disjoint_requests(self):
        training = {question(r) for r in panels("train", 576, varied=True)}
        batch = prompts() + prompts(reserved=True)
        self.assertEqual(len({p["id"] for p in batch}), 3168)
        self.assertEqual(len({p["messages"][1]["content"] for p in batch} - training), 3168)

    def test_pairing(self):
        for name in ("field", "fresh"):
            for row in cohort(name):
                alt, ind = repeat(row)
                a, b = row["fields"][2:]
                self.assertNotEqual(alt["id"], row["id"])
                both = row["requests"] + across(row)["requests"]
                self.assertEqual(len({tuple(r[f] for f in row["fields"]) for r in both}), 6)
                self.assertEqual(repeat(alt)[0], row)
                self.assertEqual(sum(i != j for i, j in zip(row["requests"], alt["requests"], strict=True)), 1)
                self.assertNotEqual(alt["requests"][ind][a], alt["requests"][ind][b])
                for flag in (a, b):
                    self.assertNotEqual(alt["requests"][ind][flag], row["requests"][ind][flag])

    def test_invalid_input(self):
        row = next(cohort("field"))
        with self.assertRaises(ValueError):
            paired_inputs(row["fields"], [row["requests"][0]] * 3)
        self.assertIsNone(sentence_lookup("Urgent A (now). Urgent B (wait).", "Urgent"))
        self.assertIsNone(sentence_lookup("prepaid orders use C (desk).", "paid"))

    def test_conflict_fails_instead_of_voting(self):
        row = next(cohort("fresh"))
        alt, ind = repeat(row)
        changed = target(alt)
        j = (ind + 1) % 3
        changed[j] = CODES[(CODES.index(changed[j]) + 1) % len(CODES)]
        status, claims = review(row, "candidate_code", json.dumps(target(row)), json.dumps(changed), "four")
        self.assertEqual((status, claims), ("conflict", []))
        self.assertEqual(tally(row, False, status, claims)["clean_verdicts"], 0)
        self.assertEqual(review(row, "candidate_code", "[]", "[]", "four"), ("invalid", []))
        self.assertEqual(review(row, "candidate_code", json.dumps(target(row)), "[]", "four"), ("invalid", []))

    def test_guard_and_boundary(self):
        for name in ("field", "fresh"):
            for row in list(cohort(name))[:12]:
                alt, _ = repeat(row)
                for ex, source, broken in variants(row):
                    status, claims = review(
                        ex, source, json.dumps(target(row)), json.dumps(target(across(row))), "six"
                    )
                    self.assertEqual(tally(ex, broken, status, claims)["clean_verdicts"], 1)
                    rotated = [json.dumps(target(turn)) for turn in rotations(row)]
                    rotated[1] = json.dumps(["D"] * 3)
                    status, claims = review(ex, source, json.dumps(target(row)), rotated, "rotate")
                    self.assertEqual(tally(ex, broken, status, claims)["clean_verdicts"], 1)
                    status, claims = review(
                        ex, source, json.dumps(target(row)), json.dumps(target(across(row))), "paired"
                    )
                    self.assertEqual(tally(ex, broken, status, claims)["clean_verdicts"], int(source != "one_sided"))
                    for method in ("four", "lookup"):
                        status, claims = review(ex, source, json.dumps(target(ex)), json.dumps(target(alt)), method)
                        result = tally(ex, broken, status, claims)
                        self.assertEqual(result["clean_verdicts"], int(source not in ("wrong_direction", "one_sided")))
                        self.assertEqual(result["false_reports"], 0)
