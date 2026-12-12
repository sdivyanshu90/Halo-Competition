"""Prepare and independently score the public probe benchmark."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import load_bundle, read_jsonl, write_jsonl
from .evaluation import ERRORS, REGRESSIONS, inspect, report
from .generation import VARIANTS, Task, families_for
from .probes import covered, fit_and_prompts, prepared_inputs, score_assertions


def prepare(args):
    records = list(load_bundle(args.bundle))
    args.out.mkdir(parents=True, exist_ok=False)
    if args.split == "train":
        write_jsonl(args.out / "fit.jsonl", fit_and_prompts(records, "train", args.features))
        used = {task.group for split, task, _ in records if split == "train"}
        validation = []
        for index, family in enumerate(families_for("train", True)):
            cutoff = next(number for number in range(24, 124) if f"{family}/{number}" not in used)
            for variant in VARIANTS:
                task = Task(family, cutoff, variant, (-1) ** index)
                validation.append(("train", task, task.materialize()[1]))
        write_jsonl(args.out / "validation.jsonl", fit_and_prompts(validation, "train", args.features))
    else:
        prompts, local_plan = zip(*fit_and_prompts(records, args.split, args.features), strict=True)
        write_jsonl(args.out / "prompts.jsonl", prompts)
        write_jsonl(args.out / "probe-plan.jsonl", local_plan)


def evaluate(args):
    records = [(task, problem) for split, task, problem in load_bundle(args.bundle) if split == args.split]
    expected_ids = {task.id for task, _ in records}
    plans = read_jsonl(args.plan)
    predictions = read_jsonl(args.predictions)
    by_id = {row["id"]: row["response"] for row in predictions}
    by_plan = {row["id"]: row for row in plans}
    if not records or set(by_plan) != expected_ids or len(plans) != len(by_plan):
        raise ValueError("probe plan does not match the evaluation partition")
    if not set(by_id) <= expected_ids or len(by_id) != len(predictions):
        raise ValueError("predictions contain unknown or repeated task IDs")

    rows = []
    coverage = Counter()
    assertion_total = Counter()
    available = Counter()
    families = defaultdict(list)
    for task, problem in records:
        domain, constructed, truth = inspect(task)
        probes, cost = prepared_inputs(problem, getattr(args, "features", False),
                                       ensure_change=getattr(args, "ensure_change", False))
        if constructed != problem or by_plan[task.id] != {"id": task.id, "inputs": probes, **cost}:
            raise ValueError("probe plan or public problem changed after export")
        raw = by_id.get(task.id)
        if raw is not None and type(raw) is not str:
            raise ValueError("prediction must be raw model text")
        result, valid, invalid, abstained = score_assertions(domain, truth, problem, probes, raw)
        assertion_total.update(probes_issued=len(probes), exact_assertions=valid,
                               invalid_slots=invalid, abstained_slots=abstained, **cost)
        witnesses = sum(answer["category"] in REGRESSIONS for answer in truth.values())
        correct = all(answer["category"] not in ERRORS for answer in truth.values())
        ground = Counter(answer["category"] for answer in truth.values())
        kinds = covered(domain, truth, probes)
        available.update(k for k in REGRESSIONS if ground[k])
        coverage.update(kinds)
        coverage["any"] += bool(kinds)
        row = {"id": task.id, "group": task.group, "family": task.family, "variant": task.variant,
               "witness_inputs": witnesses, "domain_size": len(truth), "ground_truth": dict(ground),
               "correct": correct, "probes": probes, "reachable": bool(kinds),
               "exact_probe_assertions": valid, **result}
        rows.append(row)
        families[task.family].append(row)
    write_jsonl(args.details, rows)
    return {"split": args.split, "method": "public_probe_predictions", "budget": 3,
            "metrics": report(rows), "by_family": {key: report(value) for key, value in families.items()},
            "probe_metrics": dict(assertion_total), "probe_coverage": dict(coverage),
            "coverage_denominators": {"any": sum(bool(row["witness_inputs"]) for row in rows), **available}}


def main():
    cli = argparse.ArgumentParser(prog="python -m specwitness.probe_benchmark")
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("bundle", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--split", choices=("train", "dev", "challenge"), required=True)
    prep.add_argument("--features", action="store_true")
    eval_cli = commands.add_parser("evaluate")
    for name in ("bundle", "plan", "predictions", "details"):
        eval_cli.add_argument(name, type=Path)
    eval_cli.add_argument("--split", choices=("dev", "challenge"), required=True)
    eval_cli.add_argument("--features", action="store_true")
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        sys.stdout.write(json.dumps(evaluate(args), indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
