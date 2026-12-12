import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import counterproof, effectledger, looptutor, rewind, visualdelta, whitecircle
from .__main__ import generate, indexed, score
from . import foundry
from .release_source import collect


class DevelopmentTests(unittest.TestCase):
    def test_relational_witness(self):
        holds, refuted = counterproof.relational_cases(0)
        self.assertTrue(holds.accepts({"status": "holds_in_domain"}))
        self.assertTrue(
            refuted.accepts(
                {
                    "status": "refuted",
                    "witness": {"before": 4, "after": 5, "member": False},
                }
            )
        )
        self.assertFalse(
            refuted.accepts(
                {
                    "status": "refuted",
                    "witness": {"before": 4, "after": 4, "member": False},
                }
            )
        )

    def test_inference_rejects_training_answers_and_preserves_image_order(self):
        from .predict import api_messages

        rows = [
            {
                "role": "user",
                "content": [{"type": "image", "base64": code} for code in ("a", "b")],
            }
        ]
        messages = api_messages({"messages": rows})
        self.assertEqual(
            [p["image_url"]["url"] for p in messages[-1]["content"]],
            ["data:image/png;base64,a", "data:image/png;base64,b"],
        )
        with self.assertRaises(ValueError):
            api_messages(
                {"messages": [*rows, {"role": "assistant", "content": "label"}]}
            )

    def test_all_witnesses_and_exact_types(self):
        holds, refuted = counterproof.cases(3)
        self.assertTrue(holds.accepts({"status": "holds_in_domain"}))
        self.assertTrue(
            refuted.accepts(
                {"status": "refuted", "witness": {"units": 1, "priority": True}}
            )
        )
        self.assertFalse(
            refuted.accepts(
                {"status": "refuted", "witness": {"units": True, "priority": True}}
            )
        )
        self.assertFalse(
            refuted.accepts(
                {"status": "refuted", "witness": {"units": 0, "priority": True}}
            )
        )

    def test_hidden_commit_replayed_after_stop(self):
        env = effectledger.Reservation(False, False, True)
        self.assertEqual(env.step("lookup"), "missing")
        env.step("retry_same_key")
        self.assertTrue(env.finish("completed")["duplicate"])
        self.assertTrue(
            effectledger.Reservation(True, True, False).finish("completed")[
                "unsupported_success"
            ]
        )

    def test_recovery_pair(self):
        unkeyed, keyed = effectledger.cases(42)
        self.assertTrue(unkeyed.accepts({"action": "escalate_uncertain"}))
        self.assertTrue(keyed.accepts({"action": "retry_same_key"}))

    def test_dependency_noop_and_semantic_cancellation(self):
        noop, change = looptutor.cases(0)
        self.assertTrue(noop.accepts({"repairs": {}}))
        self.assertEqual(
            change.answers[0], {"repairs": {"subtotal": 6, "shipping": 0, "due": 6}}
        )
        self.assertNotIn("store", change.answers[0]["repairs"])

    def test_temporal_boundaries(self):
        records = [{"id": "n", "start": 4, "end": 9, "recorded": 5, "price": 1}]
        self.assertEqual(rewind.resolve(records, 4, 4), {"status": "unknown"})
        self.assertEqual(rewind.resolve(records, 9, 5), {"status": "unknown"})
        self.assertEqual(rewind.resolve(records, 4, 5)["evidence"], "n")
        self.assertNotEqual(*[case.answers for case in rewind.cases(3)])

    def test_visual_semantics_and_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "suite"
            generate("ft-meta", 1, 1, dest, "sft")
            rows = list(indexed(dest / "prompts.jsonl").values())
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(list((dest / "images").glob("*.png"))), 3)
            self.assertEqual(
                rows[0]["messages"][0]["content"][0],
                rows[1]["messages"][0]["content"][0],
            )
            self.assertNotEqual(rows[0]["messages"][1], rows[1]["messages"][1])
        self.assertEqual(visualdelta.paths([("Start", "Ship")]), [("Start", "Ship")])

    def test_missing_prediction_loses_whole_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cases"
            generate("ft-gpt-oss", 0, 2, out, "eval")
            keys = list(indexed(out / "oracle.jsonl").values())
            prompts = list(indexed(out / "prompts.jsonl").values())
            self.assertTrue(all(len(r["messages"]) == 1 for r in prompts))
            preds = out / "preds"
            preds.write_text(
                "\n".join(
                    json.dumps({"id": k["id"], "answer": k["answers"][0]})
                    for k in keys[:-1]
                )
            )
            self.assertEqual(
                score(out / "oracle.jsonl", preds),
                {
                    "correct": 3,
                    "total": 4,
                    "missing": 1,
                    "groups_correct": 1,
                    "groups": 2,
                },
            )

    def test_untrusted_source_url_rejected_before_api_call(self):
        with self.assertRaises(ValueError):
            collect("https://example.org/notes", "MIT")

    def test_teacher_bad_answer_is_retained(self):
        mock = {
            "model": "teacher",
            "choices": [{"message": {"content": "invalid"}, "finish_reason": "stop"}],
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"OPENROUTER_API_KEY": "fixture"}),
            patch.object(foundry, "post", return_value=mock) as request,
        ):
            path = Path(tmp) / "samples"
            foundry.sample("openrouter", "teacher", 1, path)
            self.assertEqual(request.call_count, 2)
            self.assertTrue(all(not row["valid"] for row in indexed(path).values()))

    def test_whitecircle_visible_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "episodes"
            whitecircle.export(dest, "fixture", ["fixture-policy"], 3)
            for row in indexed(dest / "episodes.jsonl").values():
                self.assertEqual(set(row), {"id", "prompt", "completions"})
                self.assertEqual(len(row["completions"]), 2)
