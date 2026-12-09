"""Audit a frozen SpecWitness adapter's assertions on bounded museum and rental rules.

Prepare a challenge-enriched sample from the seed-73 ledger, then run each
public input through two independent reviewers and a blind repair teacher.
Score recorded predictions offline. Provider requests exclude all oracle fields.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

MODELS = {
    "review_gemma": ("openrouter", "google/gemma-3-27b-it"),
    "review_gpt": ("openrouter", "openai/gpt-oss-20b"),
    "repair": ("nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507"),
}
PROVIDERS = {
    "nebius": (
        "https://api.tokenfactory.nebius.com/v1/chat/completions",
        "NEBIUS_API_KEY",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
    ),
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(problems, ledger):
    public = {r["id"]: r["problem"] for r in read(problems)}
    buckets = defaultdict(list)
    for row in read(ledger):
        problem = public[row["id"]]
        for i, claim in enumerate(row.get("probe_assertions", [])):
            if claim["status"] not in {"exact", "wrong"}:
                continue
            key = f"{row['id']}/{i}"
            candidate = {
                "id": key,
                "group": row["group"],
                "input": {
                    "rules": problem["revised_spec"],
                    "inputs": claim["inputs"],
                    "output_type": problem["output_type"],
                },
                "assertion": [claim["claimed_expected"], claim["claimed_requirement"]],
                "oracle": [claim["expected"], claim["requirement"]],
            }
            valid = canonical(candidate["assertion"]) == canonical(candidate["oracle"])
            if valid != (claim["status"] == "exact"):
                raise ValueError("ledger and oracle disagree")
            buckets[row["group"], valid].append(candidate)
    return [
        min(rows, key=lambda r: sha256(r["id"].encode()).digest())
        for _, rows in sorted(buckets.items())
    ]


def input_for(case, mode):
    content = dict(case["input"])
    if mode == "repair":
        instruction = (
            'Apply the written rules to these inputs. Return {"answer":[output,rule_id]}. '
            "Use the stated output type and the exact key of the applicable rule."
        )
    else:
        content["assertion"] = case["assertion"]
        instruction = (
            "Check the assertion [output,rule_id] by applying the written rules to the inputs. "
            'Both fields must be exact. Return {"accept":true} or {"accept":false}.'
        )
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": canonical(content)},
    ]


def infer(case, mode):
    provider, model = MODELS[mode]
    url, env = PROVIDERS[provider]
    payload = {
        "model": model,
        "messages": input_for(case, mode),
        "temperature": 0,
        "max_tokens": 1024,
        "response_format": {"type": "json_object"},
    }
    request = Request(
        url,
        data=canonical(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ[env],
        },
    )
    with build_opener(NoRedirect()).open(request, timeout=120) as response:
        data = json.load(response)
    choice = data["choices"][0]
    try:
        prediction = json.loads(choice["message"]["content"])
    except (TypeError, ValueError):
        prediction = None
    usage = data.get("usage") or {}
    return {
        "id": case["id"],
        "model": data["model"],
        "prediction": prediction,
        "finish_reason": choice["finish_reason"],
        "usage": {
            k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "cost")
        },
    }


def prediction_map(rows):
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate case ID")
    return index


def score(cases, directory):
    runs = {
        mode: prediction_map(read(directory / (mode + ".jsonl"))) for mode in MODELS
    }
    keys = prediction_map(cases)
    if not keys or any(r.keys() != keys.keys() for r in runs.values()):
        raise ValueError("all arms must cover exactly the same cases")
    metrics = Counter()
    for case in cases:
        key = case["id"]
        correct = canonical(case["assertion"]) == canonical(case["oracle"])
        metrics["adapter_exact"] += correct
        repaired = runs["repair"][key]["prediction"]
        fix = (repaired or {}).get("answer") if isinstance(repaired, dict) else None
        fix_ok = canonical(fix) == canonical(case["oracle"])
        metrics["teacher_exact"] += fix_ok
        accepted = []
        for mode in ("review_gemma", "review_gpt"):
            reply = runs[mode][key]["prediction"]
            vote = reply.get("accept") if isinstance(reply, dict) else None
            valid = type(vote) is bool
            metrics[mode + "_parsed"] += valid
            metrics[mode + "_correct"] += valid and vote == correct
            metrics[mode + "_false_accept"] += vote is True and not correct
            metrics[mode + "_false_reject"] += vote is False and correct
            accepted.append(vote is True)
        # Retain the adapter assertion only when both reviewers endorse it.
        keep = all(accepted)
        metrics["repair_routes"] += not keep
        metrics["routed_exact"] += correct if keep else fix_ok
        metrics["wrong_to_exact"] += not correct and not keep and fix_ok
        metrics["exact_to_wrong"] += correct and not keep and not fix_ok
    return {"cases": len(cases), "groups": len({r["group"] for r in cases}), **metrics}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("problems", type=Path)
    prep.add_argument("ledger", type=Path)
    prep.add_argument("output", type=Path)
    run = sub.add_parser("run")
    run.add_argument("cases", type=Path)
    run.add_argument("mode", choices=MODELS)
    run.add_argument("output", type=Path)
    measure = sub.add_parser("score")
    measure.add_argument("cases", type=Path)
    measure.add_argument("directory", type=Path)
    args = cli.parse_args()
    if args.action == "score":
        print(json.dumps(score(read(args.cases), args.directory), indent=2))
        return
    if args.action == "prepare":
        rows = prepare(args.problems, args.ledger)
        with args.output.open("x") as stream:
            for row in rows:
                print(canonical(row), file=stream)
        return
    cases = read(args.cases)
    index = prediction_map(cases)
    done = prediction_map(read(args.output)) if args.output.exists() else {}
    if done.keys() - index.keys() or any(
        r["model"].lower() != MODELS[args.mode][1].lower() for r in done.values()
    ):
        raise ValueError("output belongs to a different experiment")
    with args.output.open("a") as stream, ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(
            lambda case: infer(case, args.mode),
            [c for c in cases if c["id"] not in done],
        ):
            print(canonical(result), file=stream, flush=True)


if __name__ == "__main__":
    main()
