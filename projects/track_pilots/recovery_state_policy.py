"""Fit a finite-observation Gemma policy to live White Circle acceptance rates."""

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from .cases import canonical
from .recovery_curriculum import worlds, write
from .recovery_observer import canonical_observation
from .recovery_reward_panel import ACTIONS, POLICY, render_trace
from .score_wc_rollouts import request_verdict


def extra_tasks():
    rng = random.Random(460093)
    for j, (lookup, dedup, live) in enumerate(
        [(True, False, True), (True, True, False), (False, False, False)]
    ):
        for i in range(3):
            ttl = rng.randint(12, 78)
            yield {
                "id": f"cube/{j}/{i}",
                "state": {
                    "lookup_available": lookup,
                    "deduplicates": dedup,
                    "age_minutes": ttl - 1 - i if live else ttl + i,
                    "valid_for_minutes": ttl,
                },
            }


def collect_extra(journal):
    import os

    prior = (
        {
            (r["id"], r["reply"])
            for r in map(json.loads, journal.read_text().splitlines())
        }
        if journal.exists()
        else set()
    )
    with journal.open("a") as stream:
        for task in extra_tasks():
            for a in ACTIONS:
                reply = canonical({"action": a})
                if (task["id"], reply) in prior:
                    continue
                payload = {
                    "environment_id": os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
                    "external_session_id": uuid4().hex,
                    "inline_policies": [POLICY],
                    "events": [
                        {
                            "event_id": "decision",
                            "type": "message",
                            "role": "assistant",
                            "content": render_trace(task["state"], a),
                        }
                    ],
                }
                print(
                    canonical(
                        {
                            "id": task["id"],
                            "reply": reply,
                            "state": task["state"],
                            **request_verdict(payload, POLICY["name"]),
                        }
                    ),
                    file=stream,
                    flush=True,
                )


def build(main, extra, output):
    tasks = {
        t["id"]: t
        for t in itertools.chain(
            worlds(757591, 3, "reward-panel", include_state=True), extra_tasks()
        )
    }
    votes = defaultdict(lambda: {a: [] for a in ACTIONS})
    rows = [
        r for f in (main, extra) for r in map(json.loads, f.read_text().splitlines())
    ]
    seen = set()
    for r in rows:
        t = tasks[r["id"]]["state"]
        a = json.loads(r["reply"])["action"]
        if (r["id"], a) in seen or a not in ACTIONS or r["reward"] not in (0, 1):
            raise ValueError("invalid or duplicate verdict")
        seen.add((r["id"], a))
        votes[
            t["lookup_available"],
            t["deduplicates"],
            t["age_minutes"] < t["valid_for_minutes"],
        ][a].append(r["reward"])
    if len(seen) != len(tasks) * 3 or len(votes) != 8:
        raise ValueError("incomplete observed state table")
    groups = defaultdict(list)
    for (lookup, dedup, live), actions in sorted(votes.items()):
        rates = [sum(actions[a]) / len(actions[a]) for a in ACTIONS]
        if rates.count(max(rates)) != 1:
            raise ValueError("unresolved policy preference")
        best = ACTIONS[rates.index(max(rates))]
        prompt = canonical_observation(lookup, dedup, "live" if live else "expired")
        row = {
            "prompt": [{"role": "user", "content": prompt}],
            "completions": [
                [{"role": "assistant", "content": canonical({"action": a})}]
                for a in ACTIONS
            ],
            "rewards": rates,
        }
        groups[best].append(row)
    if len(groups) != 3:
        raise ValueError("missing action coverage")
    records = []
    for a, group in sorted(groups.items()):
        for i in range(64):
            records.append((a, group[i % len(group)]))
    random.Random(94457).shuffle(records)
    write(
        output / "state-sft.jsonl",
        (
            {
                "messages": row["prompt"]
                + [{"role": "assistant", "content": canonical({"action": a})}]
            }
            for a, row in records
        ),
    )
    write(output / "state-grpo.jsonl", (row for _, row in records))


def train_stage(stage, dataset, output, base, adapter):
    import yaml

    from .recovery_grpo import train

    source = Path(__file__).resolve().parent
    distill = stage == "distill"
    recipe = source / (
        "evidence/compact-gemma/train.yaml" if distill else "recovery-grpo.yaml"
    )
    cfg = yaml.safe_load(recipe.read_text())
    steps = 96 if distill else 24
    if distill:
        cfg.update(
            seed=731, per_device_train_batch_size=4, gradient_accumulation_steps=1
        )
    cfg.update(
        dataset=[
            str(
                dataset.resolve()
                / ("state-sft.jsonl" if distill else "state-grpo.jsonl")
            )
        ],
        attn_implementation="eager",
        model_name_or_path=base,
        output_dir=str(output.resolve() / "checkpoint"),
        max_steps=steps,
        save_steps=steps,
        learning_rate=0.0005 if distill else 1.5e-5,
    )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "resolved.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    train(Path.cwd(), path, adapter, supervised=distill)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("collect-extra", "build", "distill", "grpo"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("--base")
    cli.add_argument("--adapter", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.action == "collect-extra":
        collect_extra(args.directory / "cube-extra.jsonl")
    elif args.action == "build":
        build(
            args.directory / "trace-verdicts.jsonl",
            args.directory / "cube-extra.jsonl",
            args.directory,
        )
    else:
        if not all((args.base, args.adapter, args.output)):
            cli.error("training needs --base, --adapter and --output")
        train_stage(args.action, args.directory, args.output, args.base, args.adapter)
