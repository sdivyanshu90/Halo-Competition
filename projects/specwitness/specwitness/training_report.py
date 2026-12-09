"""Verify and summarize a completed matched SFT development round."""

import argparse
import datetime
import json
import re
from collections import Counter
from pathlib import Path

from .comparison import compare
from .dataset import read_jsonl
from .evaluation import REGRESSIONS
from .generation import digest
from .specification import same

SEEDS = (73, 193, 911)
ARMS = ("base", "e2", "e3")
MATCHED_SETTINGS = (
    "model", "revision", "seed", "temperature", "max_new_tokens", "batch_size",
    "tasks", "prompt_digest", "prompt_tokens",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arm_summary(directory, arm, prompts):
    expected_ids = {row["id"] for row in prompts}
    summary = Counter()
    failures = Counter()
    usages = []
    for seed in SEEDS:
        prefix = directory / f"{arm}-{seed}"
        usage = load_json(prefix.with_name(prefix.name + "-usage.json"))
        if (usage["seed"] != seed or usage["prompt_digest"] != digest(prompts)
                or usage["tasks"] != len(expected_ids) or bool(usage["adapter"]) != (arm != "base")):
            raise ValueError(f"unexpected decoding provenance for {arm}, seed {seed}")
        usages.append(usage)
        ledger = read_jsonl(prefix.with_name(prefix.name + "-evidence.jsonl"))
        if len(ledger) != len(expected_ids) or {row["id"] for row in ledger} != expected_ids:
            raise ValueError(f"ledger has missing or duplicate IDs for {arm}, seed {seed}")
        report = load_json(prefix.with_name(prefix.name + "-score.json"))
        if report["split"] != "dev" or report["budget"] != 3 or report["method"] != "predictions":
            raise ValueError(f"score settings differ for {arm}, seed {seed}")
        summary.update({key: report["metrics"][key] for key in (
            "tasks", "regression_tasks", "detected_tasks", "correct_tasks", "false_accusations",
            "malformed_responses", "missing_responses", "submitted_slots",
        )})
        summary["generated_tokens"] += usage["generated_tokens"]
        for row in ledger:
            for slot in row["slots"]:
                failures[slot["status"]] += 1
                if slot.get("category") in REGRESSIONS:
                    summary["witness_location_slots"] += 1
                    if slot["status"] == "wrong_expected" and same(slot["actual"], slot["claimed_expected"]):
                        summary["copied_candidate_output"] += 1
    return {"counts": dict(summary), "slot_status": dict(failures)}, usages


def runtime_training_tokens(path):
    text = path.read_text(encoding="utf-8")
    if "SFT training completed successfully" not in text:
        raise ValueError(f"training did not complete: {path}")
    counts = re.findall(r"""['"]num_unmasked_output_tokens_seen['"]:\s*['"]?(\d+)""", text)
    if not counts:
        raise ValueError(f"training has no supervised token count: {path}")
    return int(counts[-1])


def select_checkpoint(comparisons):
    base_false = comparisons["base_vs_e2"]["false_accusations"]["baseline_mean"]
    cap = min(0.10, base_false + 0.05)
    eligible = []
    for arm in ("e2", "e3"):
        metrics = comparisons[f"base_vs_{arm}"]
        false_rate = metrics["false_accusations"]["candidate_mean"]
        detection = metrics["detection"]
        if false_rate <= cap and detection["delta"] > 0:
            eligible.append((detection["candidate_mean"], -false_rate, arm == "e2", arm))
    return cap, max(eligible)[-1] if eligible else None


def round_summary(directory, prompts, job):
    if job["status"]["stage"] != "COMPLETED":
        raise ValueError("round job did not complete")
    summaries, all_usage = {}, {}
    for arm in ARMS:
        summaries[arm], all_usage[arm] = arm_summary(directory, arm, prompts)
    for runs in zip(*(all_usage[arm] for arm in ARMS), strict=True):
        if any(any(run[key] != runs[0][key] for key in MATCHED_SETTINGS) for run in runs[1:]):
            raise ValueError("decoding settings differ between arms")

    def ledger_paths(arm):
        return [directory / f"{arm}-{seed}-evidence.jsonl" for seed in SEEDS]

    comparisons = {}
    for base, candidate in (("base", "e2"), ("base", "e3"), ("e2", "e3")):
        comparisons[f"{base}_vs_{candidate}"] = compare(
            ledger_paths(base), ledger_paths(candidate), resamples=10_000, seed=73
        )

    train_tokens = {arm: runtime_training_tokens(directory / f"{arm}-train.log") for arm in ("e2", "e3")}
    cap, winner = select_checkpoint(comparisons)
    elapsed = (datetime.datetime.fromisoformat(job["finished_at"]) -
               datetime.datetime.fromisoformat(job["started_at"])).total_seconds()
    return {
        "job_id": job["id"], "gpu_seconds": elapsed, "gpu_usd_estimate": elapsed * 2.75 / 3600,
        "seeds": SEEDS, "test_budget": 3, "development_tasks": len(prompts),
        "arms": summaries, "comparisons": comparisons,
        "trainer_unmasked_tokens": train_tokens,
        "trainer_token_budgets_match": train_tokens["e2"] == train_tokens["e3"],
        "false_accusation_ceiling": cap, "selected_checkpoint": winner,
    }


def main():
    cli = argparse.ArgumentParser(prog="python -m specwitness.training_report")
    cli.add_argument("results", type=Path)
    cli.add_argument("prompts", type=Path)
    args = cli.parse_args()
    output = round_summary(args.results, read_jsonl(args.prompts), load_json(args.results / "job-status.json"))
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
