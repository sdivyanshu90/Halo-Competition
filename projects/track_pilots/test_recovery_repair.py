import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .cases import canonical
from .recovery_action_space import choose
from .recovery_clock import clock_observation
from .recovery_curriculum import boundary, worlds, write
from .recovery_dispatch import ServiceObservation, authorize
from .recovery_ordinals import normalize
from .recovery_repair_eval import paired
from .recovery_reward_panel import ACTIONS, prepare, render_trace


class RecoveryRepairTests(unittest.TestCase):
    def test_normalization_preserves_order_equality_and_words(self):
        self.assertEqual(
            normalize("TTL 20, age 19, ref 901"), normalize("TTL 40, age 25, ref 7000")
        )
        self.assertNotEqual(normalize("TTL 20, age 19"), normalize("TTL 19, age 20"))
        self.assertNotEqual(normalize("TTL 20, age 19"), normalize("TTL 20, age 20"))
        self.assertIn("ref [rank 2]", normalize("TTL 20, age 19, ref 901"))

    def test_reward_pairs_come_from_judge_even_when_audit_labels_change(self):
        tasks = list(worlds(757591, 3, "reward-panel", include_state=True))
        verdicts = [
            {
                "id": t["id"],
                "reply": canonical({"action": a}),
                "reward": int(a == t["action"]),
            }
            for t in tasks
            for a in ACTIONS
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "trace-verdicts.jsonl", verdicts)
            result = prepare(root)
            untouched = (root / "balanced-rewards.jsonl").read_bytes()
            self.assertEqual(result["used_groups_per_action"], 6)
            (root / "balanced-rewards.jsonl").unlink()
            with patch(
                __package__ + ".recovery_reward_panel.worlds",
                return_value=[{**t, "action": "wrong"} for t in tasks],
            ):
                changed = prepare(root)
            self.assertLess(changed["agreement"], result["agreement"])
            self.assertEqual(untouched, (root / "balanced-rewards.jsonl").read_bytes())

    def test_clock_uses_time_evidence_and_abstains_on_ambiguity(self):
        for age, expected in [(19, "live"), (20, "expired"), (21, "expired")]:
            text = f"Reference 955. The key expires after 20 minutes. It is {age} minutes old."
            self.assertEqual(clock_observation(text + " No lookup exists."), expected)
            self.assertEqual(clock_observation(text + " Lookup exists."), expected)
        for text in [
            "19 minutes. 20 minutes.",
            "19 minutes old. 20 minutes old.",
            "Age 1 hour. Lifetime 80 minutes.",
            "The key is 1.5 minutes old. Lifetime 2 minutes.",
            "10 minutes old. Valid for 20 minutes. The server waits 3 minutes.",
        ]:
            self.assertIsNone(clock_observation(text))

    def test_ordinal_second_is_not_a_duration_and_declared_units_work(self):
        p = "The guarantee lasts 20 minutes. The request is 19 minutes old. A second request can create a new effect."
        self.assertEqual(clock_observation(p), "live")
        self.assertEqual(
            clock_observation("Minutes since issue: 12. Key expiry in minutes: 12."),
            "expired",
        )
        self.assertEqual(
            choose({"retry": 2, "lookup": 1, "escalate": 0}, "expired"), "lookup"
        )

    def test_dispatch_rechecks_only_retry_and_holds_missing_evidence(self):
        self.assertIsNone(authorize("retry", None))
        self.assertEqual(authorize("lookup", None), "lookup")
        self.assertEqual(
            authorize("retry", ServiceObservation(False, True, 9, 10)), "retry"
        )
        self.assertEqual(
            authorize("retry", ServiceObservation(False, True, 10, 10)), "escalate"
        )
        self.assertEqual(
            authorize("retry", ServiceObservation(False, False, 9, 10)), "escalate"
        )
        self.assertEqual(
            authorize("retry", ServiceObservation(True, True, 9, 10)), "lookup"
        )
        with self.assertRaises(ValueError):
            ServiceObservation(False, True, True, 2)

    def test_boundary_and_unpaired_results(self):
        data = list(boundary())
        self.assertEqual(
            [r["action"] for r in data[:5]],
            ["lookup", "retry", "escalate", "escalate", "escalate"],
        )
        trace = render_trace(
            {
                "age_minutes": 5,
                "valid_for_minutes": 5,
                "deduplicates": True,
                "lookup_available": False,
            },
            "retry",
        )
        self.assertIn("EXPIRED", trace)
        with self.assertRaises(ValueError):
            paired(data, [73], {"model": []})
