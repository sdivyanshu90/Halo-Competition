"""Make an offline lab from real development predictions and locally executed evidence."""

import argparse
import json
from pathlib import Path

from .baselines import propose
from .dataset import load_bundle, read_rows
from .evaluation import parse_proposal, score, summarize
from .oracle import expected_rows
from .sandbox import QueryError, run_sql

TEMPLATE = Path(__file__).with_name("lab.html")


def arm_evidence(task, response):
    case = {"response": response, "verdict": score(task, response)}
    try:
        proposal = parse_proposal(response)
        if proposal.status != "needs_clarification":
            query = task.existing_sql if proposal.status == "no_change" else proposal.sql
            case["sample_output"] = run_sql(task.pipeline, query, [task.sample])[0]
    except (QueryError, ValueError):
        pass
    return case


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("bundle", type=Path)
    cli.add_argument("predictions", type=Path, help="Recorded base-model predictions")
    cli.add_argument("output", type=Path)
    cli.add_argument("--adapter-predictions", type=Path)
    cli.add_argument("--label", default="Qwen3-4B-Instruct-2507 · Q4_K_M")
    args = cli.parse_args()
    base = {row["id"]: row["response"] for row in read_rows(args.predictions)}
    adapter = ({row["id"]: row["response"] for row in read_rows(args.adapter_predictions)}
               if args.adapter_predictions else None)
    tasks = [task for task in load_bundle(args.bundle) if task.id in base]
    if not tasks or {task.id for task in tasks} != base.keys():
        raise ValueError("predictions must correspond to tasks in this bundle")
    if adapter is not None and adapter.keys() != base.keys():
        raise ValueError("base and adapter lab records must have the same task IDs")
    cases = {}
    for task in tasks:
        case = {"problem": task.visible(), "target_status": task.status}
        case["existing_output"] = run_sql(task.pipeline, task.existing_sql, [task.sample])[0]
        case["expected_output"] = expected_rows(task.pipeline, task.current, task.sample)
        case["base"] = arm_evidence(task, base[task.id])
        case["rewrite"] = arm_evidence(task, propose(task.visible(), "rewrite"))
        if adapter is not None:
            case["adapter"] = arm_evidence(task, adapter[task.id])
        cases[task.id] = case
    arms = ["base", "rewrite"] + (["adapter"] if adapter is not None else [])
    metrics = {arm: summarize([case[arm]["verdict"] for case in cases.values()]) for arm in arms}
    payload = json.dumps({"cases": cases, "metrics": metrics, "model": args.label}).replace("<", "\\u003c")
    page = TEMPLATE.read_text().replace("[[PAYLOAD]]", payload)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(page)


if __name__ == "__main__":
    main()
