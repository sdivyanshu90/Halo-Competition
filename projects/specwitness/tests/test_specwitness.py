import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from specwitness.dataset import audit, load_bundle, training_execution_probes, training_rows, validate, write_bundle
from specwitness.evaluation import inspect, score
from specwitness.generation import Task, generate, generate_challenge, outcome
from specwitness.halo import completion_tokens
from specwitness.probe_report import select as select_probe_checkpoint
from specwitness.probes import arithmetic_facts, fit_and_prompts, prepared_inputs, score_assertions, shortlist
from specwitness.oracle import reference
from specwitness.specification import Program
from specwitness.training_report import select_checkpoint


class SpecificationTests(unittest.TestCase):
    def test_independent_boundary_fixtures(self):
        fixtures = (
            ("shipping", {"subtotal": 30, "premium": False}, 0, "shipping_minimum"),
            ("shipping", {"subtotal": 29, "premium": True}, 0, "premium"),
            ("discount", {"units": 31, "clearance": False}, 4, "bulk"),
            ("discount", {"units": 31, "clearance": True}, 0, "clearance"),
            ("inventory", {"stock": 38, "reserved": 9, "state": "normal"}, "order", "reorder"),
            ("inventory", {"stock": 38, "reserved": 9, "state": "frozen"}, "hold", "frozen"),
            ("scheduling", {"start": 25, "duration": 5, "holiday": False}, "same_day", "finish"),
            ("subscription", {"failed_days": 30, "state": "active", "grace": True}, "active", "expiry"),
            ("subscription", {"failed_days": 30, "state": "trial", "grace": False}, "trial", "trial"),
            ("delivery", {"distance": 11, "weight": 8, "oversize": False}, "consolidate", "consolidation"),
            ("delivery", {"distance": 11, "weight": 8, "oversize": True}, "freight", "oversize"),
        )
        for family, inputs, expected, requirement in fixtures:
            with self.subTest(family=family, inputs=inputs):
                self.assertEqual(reference(family, 30, inputs), (expected, requirement))
                _, _, truth = inspect(Task(family, 30, "correct"))
                self.assertEqual(truth[tuple(inputs.values())]["actual"], expected)

    def test_restricted_syntax(self):
        for source in ("def run(x): return len(x)", "def run(x): return x.bit_length",
                       "def run(x): return", "def run(x=1): return x",
                       "def run(x): return 1\nprint(1)"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                Program.parse(source, ("x",))

    def test_revision_and_preexisting_classifications(self):
        for values, label in (
            ((0, 8, 0, 8), "intended_change"),
            ((0, 8, 0, 0), "missed_revision"),
            ((0, 0, 0, 8), "preserved_rule_regression"),
            ((0, 0, 8, 8), "persistent_defect"),
            ((0, 0, 8, 9), "other_preexisting_error"),
        ):
            self.assertEqual(outcome(*values, "rule")["category"], label)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.domain, _, self.truth = inspect(Task("shipping", 30, "operator"))
        self.witness = {"inputs": {"subtotal": 30, "premium": False},
                        "expected": 0, "requirement": "shipping_minimum"}

    def score(self, tests, budget=3, found=True):
        return score(self.domain, self.truth, json.dumps({"found": found, "tests": tests}), budget)

    def test_strict_assertion_and_requirement(self):
        self.assertTrue(self.score([self.witness])["detected"])
        wrong_type = self.score([{**self.witness, "expected": False}])
        self.assertEqual(wrong_type["slots"][0]["status"], "wrong_expected")
        wrong_rule = self.score([{**self.witness, "requirement": "premium"}])
        self.assertEqual(wrong_rule["slots"][0]["status"], "wrong_requirement")
        self.assertFalse(self.score([self.witness], found=False)["detected"])

    def test_bad_slots_consume_budget(self):
        wrong = {**self.witness, "expected": 8}
        invalid = {**self.witness, "inputs": {"subtotal": 30, "premium": 0}}
        result = self.score([invalid, wrong, self.witness], budget=2)
        self.assertFalse(result["detected"])
        self.assertEqual(result["excess"], 1)
        self.assertEqual([slot["status"] for slot in result["slots"]], ["invalid_input", "wrong_expected"])
        result = self.score([wrong, self.witness])
        self.assertFalse(result["detected"])
        self.assertEqual(result["slots"][1]["status"], "duplicate_input")

    def test_malformed_missing_and_empty_accusation(self):
        for raw in ('{"found":true,"found":false,"tests":[]}', '[' * 30_000,
                    '{"found":1,"tests":[]}', '{"found":true,"tests":[NaN]}',
                    '{"found":true,"tests":[' + '[' * 2000 + ']}'):
            self.assertEqual(score(self.domain, self.truth, raw, 1)["status"], "malformed")
        self.assertEqual(score(self.domain, self.truth, None, 1)["status"], "missing")
        self.assertTrue(self.score([])["accused"])

    def test_batched_token_count_excludes_post_eos_padding(self):
        self.assertEqual(completion_tokens([11, 22, 99, 0, 0], {99, 0}), [11, 22, 99])
        self.assertEqual(completion_tokens([11, 22], {99, 0}), [11, 22])

    def test_public_shortlist_and_typed_assertions_keep_fixed_slots(self):
        task = Task("shipping", 30, "operator")
        domain, public, truth = inspect(task)
        inputs, cost = shortlist(public, 3)
        self.assertIn({"subtotal": 30, "premium": False}, inputs)
        self.assertEqual(cost["public_program_calls"], 2 * len(list(domain)))
        self.assertEqual(shortlist(public, 3)[0], inputs)
        targets = [[truth[domain.key(item)]["expected"], truth[domain.key(item)]["requirement"]]
                   for item in inputs]
        self.assertTrue(score_assertions(domain, truth, public, inputs, json.dumps(targets))[0]["detected"])
        wrong_types = [[False, rule] for _, rule in targets]
        result, _, invalid, _ = score_assertions(domain, truth, public, inputs, json.dumps(wrong_types))
        self.assertFalse(result["detected"])
        self.assertEqual(invalid, 3)
        self.assertEqual(score_assertions(domain, truth, public, inputs, "[]")[0]["status"], "malformed")

    def test_arithmetic_features_preserve_public_probe_set_and_expose_only_values(self):
        _, public, _ = inspect(Task("inventory", 30, "operator"))
        item = {"stock": 32, "reserved": 2, "state": "normal"}
        self.assertEqual(arithmetic_facts(public, [item]), [[{
            "expression": "stock - reserved", "value": 30, "relations": [[30, "equal"]],
        }]])
        baseline = shortlist(public, 3)[0]
        augmented, _ = prepared_inputs(public, True)
        self.assertEqual({json.dumps(row, sort_keys=True) for row in baseline},
                         {json.dumps(row, sort_keys=True) for row in augmented})


class DatasetTests(unittest.TestCase):
    def test_augmented_probe_labels_follow_their_input_order(self):
        task = Task("warranty", 41, "counterfactual", 1)
        domain, public, truth = inspect(task)
        rows = list(fit_and_prompts([("train", task, public)], "train", features=True))
        self.assertEqual(len(rows), 2)
        inputs_by_row = []
        for row in rows:
            prompts = row["messages"]
            visible = json.loads(prompts[1]["content"])
            inputs = visible["inputs"]
            self.assertEqual(len({domain.key(item) for item in inputs}), 3)
            expected = [[truth[domain.key(item)]["expected"], truth[domain.key(item)]["requirement"]]
                        for item in inputs]
            self.assertEqual(json.loads(prompts[-1]["content"]), expected)
            inputs_by_row.append(set(map(domain.key, inputs)))
        self.assertNotEqual(*inputs_by_row)

    def test_execution_probes_hold_input_and_candidate_fixed(self):
        records = [(split, task, task.materialize()[1])
                   for split, task in generate(173, 1, splits=("train",), expanded=True)
                   if task.family == "warranty"]
        probes = list(training_execution_probes(records, "train", 3))[-2:]
        prompts = [json.loads(row["messages"][1]["content"]) for row in probes]
        answers = [json.loads(row["messages"][2]["content"]) for row in probes]
        self.assertEqual(prompts[0]["probe_input"], prompts[1]["probe_input"])
        self.assertEqual(prompts[0]["candidate_code"], prompts[1]["candidate_code"])
        self.assertEqual(answers[0]["actual"], answers[1]["actual"])
        self.assertNotEqual(answers[0]["expected"], answers[1]["expected"])
        self.assertEqual([answer["violation"] for answer in answers], [True, False])

    def test_challenge_has_the_same_specifications_under_opposite_labels(self):
        records = [(split, task, task.materialize()[1]) for split, task in generate_challenge(41621, 1)]
        self.assertEqual(validate(records)["groups"], 2)
        self.assertEqual(len(records), 24)
        for family in ("museum", "rental"):
            labels = {
                variant: Counter(json.dumps(public["revised_spec"], sort_keys=True)
                                 for _, task, public in records
                                 if task.family == family and task.variant == variant)
                for variant in ("correct", "counterfactual")
            }
            self.assertEqual(labels["correct"], labels["counterfactual"])

    def test_selection_requires_more_detection_within_the_false_accusation_cap(self):
        trials = {
            "base_vs_e2": {"detection": {"delta": 0.25, "candidate_mean": 0.25},
                           "false_accusations": {"baseline_mean": 0.02, "candidate_mean": 0.06}},
            "base_vs_e3": {"detection": {"delta": 0.45, "candidate_mean": 0.45},
                           "false_accusations": {"baseline_mean": 0.02, "candidate_mean": 0.09}},
        }
        cap, winner = select_checkpoint(trials)
        self.assertAlmostEqual(cap, 0.07)
        self.assertEqual(winner, "e2")
        trials["base_vs_e2"]["detection"]["delta"] = 0
        self.assertIsNone(select_checkpoint(trials)[1])

    def test_expanded_training_keeps_holdouts_and_balances_requirement_deltas(self):
        original = list(generate(173, 2))
        expanded = list(generate(173, 2, expanded=True))
        self.assertEqual(
            [pair for pair in original if pair[0] != "train"],
            [pair for pair in expanded if pair[0] != "train"],
        )
        train = [task for split, task in expanded if split == "train"]
        counts = {}
        for variant in ("correct", "counterfactual"):
            counts[variant] = Counter(task.revised_cutoff - task.old_cutoff
                                      for task in train if task.variant == variant)
        self.assertEqual(counts["correct"], counts["counterfactual"])
        self.assertEqual(set(counts["correct"]), {-1, 1})
        records = [(split, task, task.materialize()[1]) for split, task in expanded]
        self.assertTrue(audit(records)["passed"])
        self.assertEqual(validate(records)["groups"], 20)

    def test_generation_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "pilot"
            manifest = write_bundle(bundle, generate(173, 2), 173)
            records = list(load_bundle(bundle))
            self.assertEqual(manifest["tasks"], 72)
            self.assertEqual(validate(records)["groups"], 12)
            self.assertTrue(audit(records)["passed"])
            aligned = list(training_rows(records, "train", 3, "counterfactual"))
            unrelated = list(training_rows(records, "train", 3, "unrelated"))
            self.assertEqual(aligned[:24], unrelated[:24])
            seen = []
            for rows in (aligned, unrelated):
                problems, answers = [], []
                for row in rows[24:]:
                    messages = row["messages"]
                    problems.extend(json.dumps(problem, sort_keys=True)
                                    for problem in json.loads(messages[1]["content"])["problems"])
                    answers.extend(json.dumps(answer, sort_keys=True)
                                   for answer in json.loads(messages[2]["content"])["answers"])
                seen.append((Counter(problems), Counter(answers)))
            self.assertEqual(*seen)
            for aligned_row, unrelated_row in zip(aligned[24:], unrelated[24:]):
                aligned_problems = json.loads(aligned_row["messages"][1]["content"])["problems"]
                unrelated_problems = json.loads(unrelated_row["messages"][1]["content"])["problems"]
                self.assertEqual(aligned_problems[0]["candidate_code"], aligned_problems[1]["candidate_code"])
                self.assertNotEqual(unrelated_problems[0]["candidate_code"], unrelated_problems[1]["candidate_code"])


class ProbeSelectionTests(unittest.TestCase):
    def test_feature_round_precision_path_keeps_detection_and_false_alarm_limits(self):
        def result(detection, false_alarm_rate):
            return {
                "detection": {"baseline_mean": 0.30, "candidate_mean": detection, "delta": detection - 0.30},
                "false_accusations": {
                    "baseline_mean": 0.20, "candidate_mean": false_alarm_rate, "delta": false_alarm_rate - 0.20,
                },
            }

        competitive = {"p108": result(0.29, 0.08), "p216": result(0.36, 0.11)}
        self.assertIsNone(select_probe_checkpoint(competitive))
        self.assertEqual(select_probe_checkpoint(competitive, features=True), "p108")
        self.assertIsNone(select_probe_checkpoint({"p108": result(0.27, 0.01)}, features=True))


class CliTests(unittest.TestCase):
    def test_local_round_trip(self):
        def command(*args):
            result = subprocess.run([sys.executable, "-m", "specwitness", *map(os.fspath, args)],
                                    check=True, capture_output=True, text=True)
            return json.loads(result.stdout) if result.stdout else None

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            pilot, fresh = directory / "pilot", directory / "fresh"
            command("generate", pilot, "--groups", "1")
            command("validate", pilot)
            command("fresh", fresh, "--seed", "83", "--against", pilot)
            self.assertEqual(command("validate", fresh)["groups"], 1)
            details = directory / "evidence.jsonl"
            result = command("evaluate", fresh, "--split", "fresh", "--budget", "1",
                             "--baseline", "exhaustive", "--details", details)
            self.assertEqual(result["metrics"]["detected_tasks"], 4)
            self.assertEqual(result["metrics"]["correct_tasks"], 2)
            self.assertEqual(len(details.read_text().splitlines()), 6)
            comparison = command("compare", "--baseline", details, "--candidate", details,
                                 "--resamples", "100")
            self.assertEqual(comparison["detection"]["delta"], 0)
            self.assertEqual(comparison["detection"]["scored_task_seed_pairs"], 4)
            self.assertIsNone(comparison["detection"]["group_bootstrap_95"])
            prompts = directory / "prompts.jsonl"
            command("prompts", fresh, prompts, "--split", "fresh", "--omit-specifications")
            with prompts.open() as stream:
                prompt = json.loads(json.loads(stream.readline())["messages"][1]["content"])
            self.assertNotIn("old_spec", prompt)
            self.assertNotIn("family", prompt)


if __name__ == "__main__":
    unittest.main()
