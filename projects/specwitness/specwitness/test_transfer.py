"""The optional change probe has a fixed budget and never observes the oracle."""

import unittest

from .dataset import validate
from .generation import VARIANTS, Task, generate_challenge
from .probes import shortlist


class ProbeTests(unittest.TestCase):
    def test_budget(self):
        for family in ("discount", "museum", "rental", "freight", "royalties"):
            for name in VARIANTS:
                task = Task(family, 65, name, -1)
                domain, public, old, candidate = task.materialize()
                original, cost = shortlist(public, 3)
                modified, new_cost = shortlist(public, 3, ensure_change=True)
                self.assertEqual(new_cost, cost)
                self.assertEqual(original[:2], modified[:2])
                self.assertEqual(len({domain.key(p) for p in modified}), 3)
                if any(old(p) != candidate(p) for p in domain):
                    self.assertTrue(any(old(p) != candidate(p) for p in modified))
                if any(old(p) != candidate(p) for p in original):
                    self.assertEqual(modified, original)
                self.assertEqual(shortlist(public, 2, ensure_change=True)[0], original[:2])

    def test_transfer(self):
        cases = [(s, t, t.materialize()[1]) for s, t in generate_challenge(83107, 1, transfer=True)]
        self.assertEqual(validate(cases)["groups"], 2)
