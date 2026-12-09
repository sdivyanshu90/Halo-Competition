import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .analysis import compare
from .baselines import BASELINES, propose
from .dataset import audit, create_bundle, load_bundle, prompt, read_rows, train_rows, validate, write_rows
from .evaluation import score, summarize


def main():
    parser = argparse.ArgumentParser(prog="datasuture")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, seed in [("generate", 20261206), ("fresh", 20261209), ("challenge", 20261212)]:
        sub = commands.add_parser(command)
        sub.add_argument("bundle", type=Path)
        sub.add_argument("--seed", type=int, default=seed)
    sub = commands.add_parser("audit")
    sub.add_argument("bundle", type=Path)
    sub.add_argument("--against", type=Path)
    sub = commands.add_parser("validate")
    sub.add_argument("bundle", type=Path)
    sub.add_argument("--jobs", type=int, default=4)
    for command in ("prompts", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("bundle", type=Path)
        sub.add_argument("--split", required=True, choices=("train", "dev", "test", "fresh", "challenge"))
        sub.add_argument("--groups", type=int, help="Score the first N complete groups for a smoke test")
        sub.add_argument("output", type=Path)
        if command == "prompts":
            sub.add_argument("--basic", action="store_true")
            sub.add_argument("--without-contract", action="store_true")
        else:
            modes = sub.add_mutually_exclusive_group(required=True)
            modes.add_argument("--baseline", choices=BASELINES)
            modes.add_argument("--predictions", type=Path)
            sub.add_argument("--jobs", type=int, default=4)
    sub = commands.add_parser("export-sft")
    sub.add_argument("bundle", type=Path)
    sub.add_argument("output", type=Path)
    sub.add_argument("--inner-validation", type=Path)
    sub.add_argument("--arm", choices=("single", "standard", "counterfactual"), required=True)
    sub = commands.add_parser("compare")
    sub.add_argument("--baseline", type=Path, nargs="+", required=True)
    sub.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "compare":
        result = compare(*[[list(read_rows(path)) for path in arm] for arm in (args.baseline, args.candidate)])
    elif args.command in {"generate", "fresh", "challenge"}:
        tasks = create_bundle(args.bundle, args.seed, fresh=args.command == "fresh", stress=args.command == "challenge")
        result = {"tasks": len(tasks), "seed": args.seed, "bundle": str(args.bundle)}
    else:
        tasks = load_bundle(args.bundle)
        if args.command == "audit":
            result = audit(tasks + (load_bundle(args.against) if args.against else []))
        elif args.command == "validate":
            result = validate(tasks, args.jobs)
        elif args.command == "export-sft":
            issues = audit(tasks)["errors"]
            if issues:
                raise ValueError(f"dataset audit failed: {issues}")
            training = [task for task in tasks if task.pipeline.split == "train"]
            verified = validate(training, jobs=4)
            if not training or verified["errors"]:
                raise ValueError(f"no valid training export: {verified}")
            if args.inner_validation:
                validation_groups = {
                    sorted({task.group for task in training if task.pipeline.name == name})[-1]
                    for name in {task.pipeline.name for task in training}
                }
                validation_rows = list(train_rows([task for task in training if task.group in validation_groups], "single"))
                training = [task for task in training if task.group not in validation_groups]
                write_rows(args.inner_validation, validation_rows)
            rows = list(train_rows(training, args.arm))
            write_rows(args.output, rows)
            result = {"output": str(args.output), "arm": args.arm, "rows": len(rows)}
        else:
            tasks = [task for task in tasks if task.pipeline.split == args.split]
            if args.groups is not None:
                if args.groups < 1:
                    parser.error("--groups requires a positive number")
                groups = set(sorted({task.group for task in tasks})[:args.groups])
                tasks = [task for task in tasks if task.group in groups]
            if not tasks:
                parser.error("no tasks in the selected partition")
            if args.command == "prompts":
                write_rows(args.output, (
                    {"id": t.id, "messages": prompt(t, strong=not args.basic, contract=not args.without_contract)}
                    for t in tasks
                ))
                result = {"output": str(args.output), "tasks": len(tasks)}
            else:
                predictions = {}
                if args.predictions:
                    valid_ids = {task.id for task in tasks}
                    for row in read_rows(args.predictions):
                        identifier = row["id"]
                        if identifier not in valid_ids or identifier in predictions:
                            raise ValueError(f"unexpected or duplicate prediction ID: {identifier}")
                        predictions[identifier] = row

                def evaluate(task):
                    if args.baseline:
                        return score(task, propose(task.visible(), args.baseline))
                    prediction = predictions.get(task.id, {})
                    result = score(task, prediction.get("response"))
                    result["inference"] = prediction.get("inference")
                    return result

                with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                    rows = list(pool.map(evaluate, tasks))
                write_rows(args.output, rows)
                result = summarize(rows)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("errors"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
