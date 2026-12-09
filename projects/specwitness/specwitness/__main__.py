"""Local SpecWitness pilot commands."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .baselines import propose
from .comparison import compare
from .dataset import (audit, load_bundle, model_prompt, read_jsonl, training_execution_probes,
                      training_rows, validate,
                      write_bundle, write_jsonl)
from .evaluation import ERRORS, REGRESSIONS, exact_random_rate, inspect, report, score
from .generation import FAMILIES, VARIANTS, Task, generate, generate_challenge


def emit(value):
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def read_predictions(path, allowed):
    predictions = {}
    for row in read_jsonl(path):
        if (type(row) is not dict or row.keys() != {"id", "response"}
                or type(row["id"]) is not str or row["id"] not in allowed or row["id"] in predictions):
            raise ValueError("unexpected or duplicate prediction ID")
        payload = row["response"]
        predictions[row["id"]] = payload if isinstance(payload, str) else json.dumps(payload)
    return predictions


def evaluate(records, args):
    chosen = [(task, problem) for split, task, problem in records if args.split == split]
    if not chosen:
        raise ValueError(f"empty requested split: {args.split}")
    predictions = read_predictions(args.predictions, {task.id for task, _ in chosen}) if args.predictions else {}
    rows, rates = [], []
    by_group = defaultdict(dict)
    for task, _ in chosen:
        domain, problem, truth = inspect(task)
        witnesses = sum(value["category"] in REGRESSIONS for value in truth.values())
        correct = all(value["category"] not in ERRORS for value in truth.values())
        if args.baseline:
            raw = propose(args.baseline, task.id, domain, problem, truth, args.budget, args.seed)
        else:
            raw = predictions.get(task.id)
        result = score(domain, truth, raw, args.budget)
        counts = Counter(value["category"] for value in truth.values())
        row = {"id": task.id, "family": task.family, "variant": task.variant,
               "group": task.group, "witness_inputs": witnesses,
               "domain_size": len(truth), "correct": correct, "ground_truth": dict(counts), **result}
        rows.append(row)
        by_group[task.group, task.direction][task.variant] = row
        if witnesses:
            rates.append(exact_random_rate(len(truth), witnesses, args.budget))

    def decision(row):
        if row["status"] != "parsed":
            return False
        if row["correct"]:
            return not row["accused"] and all(slot["status"] == "verified_assertion" for slot in row["slots"])
        return row["detected"]

    def pair_rate(first, second):
        pairs = [variants for variants in by_group.values() if {first, second} <= variants.keys()]
        return sum(decision(pair[first]) and decision(pair[second]) for pair in pairs) / len(pairs) if pairs else None

    if args.details:
        write_jsonl(args.details, rows)
    method = args.baseline or "predictions"
    summary = {
        "split": args.split, "budget": args.budget, "method": method,
        "oracle_assisted": bool(args.baseline), "seed": args.seed if args.baseline else None,
        "metrics": report(rows),
        "by_family": {family: report([row for row in rows if row["family"] == family])
                      for family in sorted({row["family"] for row in rows})},
        "by_variant": {variant: report([row for row in rows if row["variant"] == variant])
                       for variant in sorted({row["variant"] for row in rows})},
        "uniform_oracle_expected_detection": sum(rates) / len(rates) if rates else None,
        "mean_witness_fraction": (sum(row["witness_inputs"] / row["domain_size"]
                                      for row in rows if row["witness_inputs"]) / len(rates)
                                  if rates else None),
        "counterfactual_pair_accuracy": pair_rate("correct", "counterfactual"),
        "faulty_refactor_pair_accuracy": pair_rate("operator", "faulty_refactor"),
        "correct_refactor_pair_accuracy": pair_rate("correct", "correct_refactor"),
    }
    summary["regression_types"] = {
        category: {
            "tasks_with_witness": sum(category in row["ground_truth"] for row in rows),
            "tasks_detected": sum(any(slot["status"] == "verified_witness"
                                      and slot.get("category") == category for slot in row["slots"])
                                  for row in rows),
        }
        for category in sorted(REGRESSIONS)
    }
    emit(summary)


def main():
    cli = argparse.ArgumentParser(prog="python -m specwitness")
    commands = cli.add_subparsers(dest="command", required=True)
    create = commands.add_parser("generate", help="generate the reproducible development pilot")
    create.add_argument("out", type=Path)
    create.add_argument("--seed", type=int, default=173)
    create.add_argument("--groups", type=int, default=12)
    create.add_argument("--expanded-training", action="store_true")
    challenge = commands.add_parser("generate-challenge", help="generate the mirrored final challenge")
    challenge.add_argument("out", type=Path)
    challenge.add_argument("--seed", type=int, required=True)
    challenge.add_argument("--groups", type=int, default=12)

    fresh = commands.add_parser("fresh", help="generate an unseen parameter group for replay")
    fresh.add_argument("out", type=Path)
    fresh.add_argument("--seed", type=int, required=True)
    fresh.add_argument("--against", type=Path, required=True)
    fresh.add_argument("--family", choices=FAMILIES["test"], default="delivery")
    comparison = commands.add_parser("compare", help="bootstrap paired score ledgers by task group")
    comparison.add_argument("--baseline", type=Path, nargs="+", required=True)
    comparison.add_argument("--candidate", type=Path, nargs="+", required=True)
    comparison.add_argument("--resamples", type=int, default=10_000)
    comparison.add_argument("--seed", type=int, default=73)
    for name in ("validate", "audit", "prompts", "export-sft", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument("bundle", type=Path)
        if name in ("prompts", "export-sft", "evaluate"):
            modes = ("train", "dev") if name == "export-sft" else (*FAMILIES, "fresh", "challenge")
            sub.add_argument("--split", choices=modes, required=True)
            sub.add_argument("--budget", choices=range(1, 6), type=int, default=3)
            if name != "evaluate":
                sub.add_argument("out", type=Path)
    evaluate_cli = commands.choices["evaluate"]
    method = evaluate_cli.add_mutually_exclusive_group(required=True)
    method.add_argument("--baseline", choices=("random", "boundary", "stratified", "exhaustive"))
    method.add_argument("--predictions", type=Path)
    evaluate_cli.add_argument("--seed", type=int, default=73)
    evaluate_cli.add_argument("--details", type=Path)
    commands.choices["prompts"].add_argument("--strong", action="store_true")
    commands.choices["prompts"].add_argument("--omit-specifications", action="store_true")
    commands.choices["prompts"].add_argument("--worked-example", action="store_true")
    commands.choices["export-sft"].add_argument(
        "--pairing", choices=("none", "unrelated", "counterfactual", "execution-probes"), default="none"
    )
    commands.choices["export-sft"].add_argument("--seed", type=int, default=73)

    args = cli.parse_args()
    try:
        if args.command == "generate":
            emit(write_bundle(args.out, generate(args.seed, args.groups, expanded=args.expanded_training), args.seed))
            return
        if args.command == "generate-challenge":
            emit(write_bundle(args.out, generate_challenge(args.seed, args.groups), args.seed))
            return
        if args.command == "compare":
            emit(compare(args.baseline, args.candidate, args.resamples, args.seed))
            return
        if args.command == "fresh":
            seen = {task.cutoff for _, task, _ in load_bundle(args.against) if task.family == args.family}
            available = sorted(set(range(24, 124)) - seen)
            if not available:
                raise ValueError("reference bundle uses every cutoff in this family")
            cutoff = random.Random(args.seed).choice(available)
            pairs = [("fresh", Task(args.family, cutoff, variant)) for variant in VARIANTS]
            emit(write_bundle(args.out, pairs, args.seed))
            return
        records = list(load_bundle(args.bundle))
        match args.command:
            case "audit":
                result = audit(records)
                emit(result)
                if not result["passed"]:
                    raise SystemExit(1)
            case "validate":
                emit(validate(records))
            case "prompts":
                rows = [{"id": task.id, "messages": model_prompt(
                    problem, args.budget, args.strong, args.omit_specifications, args.worked_example
                )}
                        for split, task, problem in records if split == args.split]
                if not rows:
                    raise ValueError(f"empty requested split: {args.split}")
                write_jsonl(args.out, rows)
            case "export-sft":
                if args.pairing == "execution-probes":
                    rows = list(training_execution_probes(records, args.split, args.budget, args.seed))
                else:
                    rows = list(training_rows(records, args.split, args.budget, args.pairing, args.seed))
                if not rows:
                    raise ValueError(f"empty requested split: {args.split}")
                write_jsonl(args.out, rows)
            case "evaluate":
                evaluate(records, args)
    except (OSError, ValueError, SyntaxError) as error:
        cli.exit(2, f"{cli.prog}: {error}\n")


if __name__ == "__main__":
    main()
