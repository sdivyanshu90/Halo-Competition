"""Incrementally score the probe round and apply the preregistered development gate."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from .comparison import compare
from .dataset import read_jsonl
from .generation import digest
from .probe_benchmark import evaluate

ARMS = ("base", "p108", "p216")
SEEDS = (73, 193, 911)
SETTINGS = ("model", "revision", "seed", "tasks", "prompt_digest", "prompt_tokens",
            "temperature", "max_new_tokens", "batch_size")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def select(pairs, features=False):
    eligible = []
    for arm, result in pairs.items():
        detection, false_alarms = result["detection"], result["false_accusations"]
        ceiling = min(0.10, false_alarms["baseline_mean"] + 0.05)
        detection_gain = detection["delta"] >= 0.05
        precision_gain = (features and detection["delta"] >= -0.02 and false_alarms["delta"] <= -0.05)
        if (detection_gain or precision_gain) and false_alarms["candidate_mean"] <= ceiling:
            utility = detection["candidate_mean"]
            if features:
                utility -= false_alarms["candidate_mean"]
            eligible.append((utility, detection["candidate_mean"], -false_alarms["candidate_mean"],
                             arm == "p108", arm))
    return max(eligible)[-1] if eligible else None


def progress(args):
    prompts = read_jsonl(args.design / "prompts.jsonl")
    expected_ids = {row["id"] for row in prompts}
    expected_digest = digest(prompts)
    observed = defaultdict(dict)
    ledgers = defaultdict(dict)
    lines = ["# Probe-conditioned development benchmark", "",
             "| Seed | Model | Detected | False accusations | Exact assertions | Malformed | Generated tokens |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        for arm in ARMS:
            prefix = args.results / f"{arm}-{seed}"
            path = prefix.with_suffix(".jsonl")
            usage_path = prefix.with_name(prefix.name + "-usage.json")
            if not path.is_file() or not usage_path.is_file() or not usage_path.stat().st_size:
                lines.append(f"| {seed} | {arm} | Pending | — | — | — | — |")
                continue
            usage = read_json(usage_path)
            expected = (seed, len(expected_ids), expected_digest, 128, 12, 0.2)
            fields = ("seed", "tasks", "prompt_digest", "max_new_tokens", "batch_size", "temperature")
            if (tuple(usage[key] for key in fields) != expected
                    or bool(usage["adapter"]) != (arm != "base")
                    or arm != "base" and not usage["adapter"].endswith(f"checkpoint-{arm[1:]}")):
                raise ValueError(f"inference provenance mismatch for {arm} seed {seed}")
            if observed[seed]:
                other = next(iter(observed[seed].values()))
                if any(usage[key] != other[key] for key in SETTINGS):
                    raise ValueError(f"paired decoding mismatch at seed {seed}")
            observed[seed][arm] = usage
            predictions = read_jsonl(path)
            actual_ids = {row["id"] for row in predictions}
            if not actual_ids <= expected_ids or len(actual_ids) != len(predictions):
                raise ValueError(f"prediction identities mismatch for {arm} seed {seed}")
            if len(predictions) < len(expected_ids):
                # The shared mount can expose usage metadata before all prediction bytes arrive.
                lines.append(f"| {seed} | {arm} | Syncing | — | — | — | — |")
                continue
            ledger = prefix.with_name(prefix.name + "-ledger.jsonl")
            score_path = prefix.with_name(prefix.name + "-score.json")
            if not score_path.is_file():
                result = evaluate(SimpleNamespace(bundle=args.bundle, split="dev", predictions=path,
                                                  plan=args.design / "probe-plan.jsonl", details=ledger,
                                                  features=args.features))
                save_json(score_path, result)
            result = read_json(score_path)
            ledgers[arm][seed] = ledger
            metric, probes = result["metrics"], result["probe_metrics"]
            lines.append(f"| {seed} | {arm} | {metric['detected_tasks']}/{metric['regression_tasks']} | "
                         f"{metric['false_accusations']}/{metric['correct_tasks']} | "
                         f"{probes['exact_assertions']}/{probes['probes_issued']} | "
                         f"{metric['malformed_responses']} | {usage['generated_tokens']:,} |")
    pairs = {}
    for arm in ARMS[1:]:
        common = [seed for seed in SEEDS if seed in ledgers[arm] and seed in ledgers["base"]]
        if common:
            result = compare([ledgers["base"][seed] for seed in common], [ledgers[arm][seed] for seed in common],
                             resamples=10_000, seed=73)
            pairs[arm] = result
    complete = all(len(ledgers[arm]) == len(SEEDS) for arm in ARMS)
    winner = select(pairs, features=args.features) if complete else None
    lines.extend(("", f"Completed predictions {sum(len(ledgers[arm]) for arm in ARMS)}/9.",
                  f"Selected checkpoint {winner or ('none qualified' if complete else 'pending')}."))
    (args.results / "scoreboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"complete": complete, "selected_checkpoint": winner, "comparisons": pairs}


def main():
    cli = argparse.ArgumentParser(prog="python -m specwitness.probe_report")
    for name in ("bundle", "design", "results"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--features", action="store_true")
    args = cli.parse_args()
    save_json(args.results / "comparison.json", progress(args))


if __name__ == "__main__":
    main()
