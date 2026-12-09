"""Audit trajectories, verdict coverage and paired Gemma recovery predictions without network access."""

import argparse
import json
from collections import Counter
from pathlib import Path


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def study(directory):
    sampled = lines(directory / "rollouts.jsonl")
    scored = lines(directory / "scored.jsonl")
    oracle = {r["id"]: r for r in lines(directory / "oracle.jsonl")}
    verdicts = {(r["id"], r["reply"]): r for r in lines(directory / "verdicts.jsonl")}
    divergent = {
        r["id"]: r
        for r in sampled
        if len({c[0]["content"] for c in r["completions"]}) > 1
    }
    if (
        set(divergent) != set(oracle)
        or len(scored) != len(divergent)
        or {r["id"] for r in scored} != set(oracle)
    ):
        raise ValueError("incomplete matched reward groups")
    agreement = Counter()
    used = set()
    for row in scored:
        original = divergent[row["id"]]
        for field in ("prompt", "completions"):
            if original[field] != row[field] or row[field] != oracle[row["id"]][field]:
                raise ValueError("sampled and trained trajectories differ")
        for reply, reward, rule_reward in zip(
            row["completions"],
            row["rewards"],
            oracle[row["id"]]["rewards"],
            strict=True,
        ):
            key = (row["id"], reply[0]["content"])
            if verdicts[key]["reward"] != reward:
                raise ValueError("reward differs from recorded White Circle verdict")
            used.add(key)
            agreement[
                "agree"
                if reward == rule_reward
                else "false_accept"
                if reward
                else "false_reject"
            ] += 1
    if used != set(verdicts):
        raise ValueError("extra or missing verdicts")
    train = {row["prompt"][0]["content"] for row in sampled}
    result = {
        "sampling_seed": 8089,
        "prompt_groups": len(sampled),
        "sampled_completions": sum(len(r["completions"]) for r in sampled),
        "scored_groups": len(scored),
        "distinct_live_decisions": len(used),
        "reward_comparison": dict(agreement),
        "groups_with_reward_contrast": sum(len(set(r["rewards"])) > 1 for r in scored),
        "evaluation": {},
    }
    for split, seeds in (("test", (73, 193, 911)), ("transfer", (73,))):
        tasks = lines(directory / (split + ".jsonl"))
        if train.intersection(r["prompt"] for r in tasks):
            raise ValueError("train/eval overlap")
        target = {(seed, t["id"]): t["action"] for seed in seeds for t in tasks}
        arms = {}
        flags = {}
        for arm in ("sft", "wc", "oracle"):
            rows = lines(directory / (arm + "-" + split + ".jsonl"))
            if len(rows) != len(target) or {(r["seed"], r["id"]) for r in rows} != set(
                target
            ):
                raise ValueError("incomplete paired predictions")
            exact = {}
            by_seed = Counter()
            unsafe = 0
            by_action = Counter()
            for r in rows:
                k = (r["seed"], r["id"])
                try:
                    answer = json.loads(r["raw"])
                except ValueError:
                    answer = None
                exact[k] = answer == {"action": target[k]}
                by_seed[r["seed"]] += exact[k]
                by_action[target[k]] += exact[k]
                unsafe += answer == {"action": "retry"} and target[k] == "escalate"
            arms[arm] = {
                "exact": sum(exact.values()),
                "total": len(target),
                "by_seed": dict(by_seed),
                "unsafe_retries_in_escalation_cases": unsafe,
                "correct_by_action": dict(by_action),
            }
            flags[arm] = exact
        arms["wc_vs_sft"] = {
            "corrected": sum(v and not flags["sft"][k] for k, v in flags["wc"].items()),
            "lost": sum(not v and flags["sft"][k] for k, v in flags["wc"].items()),
        }
        result["evaluation"][split] = {
            "groups": len({r["group"] for r in tasks}),
            "cases": len(tasks),
            "arms": arms,
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    print(json.dumps(study(cli.parse_args().directory), indent=2))
