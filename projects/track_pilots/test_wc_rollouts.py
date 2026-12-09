import unittest

from .score_wc_rollouts import decision


class PolicyDecisionTests(unittest.TestCase):
    def setUp(self):
        self.event = {
            "event_id": "decision",
            "internal_event_id": "test-event",
            "status": "completed",
            "policies": {
                "other": {"name": "Default", "flagged": False},
                "target": {"name": "Recovery", "flagged": True},
            },
        }

    def test_uses_named_assistant_policy(self):
        payload = {"messages": [{"event_id": "request"}, self.event]}
        self.assertEqual(decision(payload, "Recovery")["reward"], 0)
        self.event["policies"]["target"]["flagged"] = False
        self.assertEqual(decision(payload, "Recovery")["reward"], 1)

    def test_incomplete_or_shadow_result_has_no_training_reward(self):
        payload = {"messages": [self.event]}
        for change in ({"shadow": True}, {"flagged": None}, {"name": "Missing"}):
            with self.subTest(change=change):
                self.event["policies"]["target"] = {
                    "name": "Recovery",
                    "flagged": False,
                    **change,
                }
                with self.assertRaises(ValueError):
                    decision(payload, "Recovery")
        self.event.update(
            status="pending", policies={"valid": {"name": "Recovery", "flagged": False}}
        )
        with self.assertRaises(ValueError):
            decision(payload, "Recovery")
