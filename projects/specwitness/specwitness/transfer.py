"""Apply both public probe policies to the same original and unseen tasks."""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from .dataset import load_bundle, read_jsonl, validate, write_bundle, write_jsonl
from .generation import generate_challenge
from .probe_benchmark import evaluate
from .probes import fit_and_prompts

SUITES = {"original": (41621, 12), "transfer": (581037, 8)}
SEEDS = (73, 193, 911)
POLICIES = {"original": False, "change": True}


def prepare(out):
    out.mkdir()
    all_inputs = []
    for suite, (seed, groups) in SUITES.items():
        bundle = out / suite
        write_bundle(bundle, generate_challenge(seed, groups, transfer=suite == "transfer"), seed)
        rows = list(load_bundle(bundle))
        logging.info("%s %s", suite, validate(rows))
        for policy, ensure in POLICIES.items():
            prompts, plan = zip(*fit_and_prompts(rows, "challenge", True, ensure_change=ensure), strict=True)
            write_jsonl(bundle / f"{policy}.jsonl", plan)
            for row in prompts:
                all_inputs.append({"id": f"{suite}/{policy}/{row['id']}", "messages": row["messages"]})
    if len({row["id"] for row in all_inputs}) != len(all_inputs):
        raise ValueError("duplicate prompt")
    write_jsonl(out / "prompts.jsonl", all_inputs)


def score(out):
    expected = [row["id"] for row in read_jsonl(out / "prompts.jsonl")]
    summary = {}
    for arm in ("base", "adapter"):
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            preds = read_jsonl(out / f"{key}.jsonl")
            if [row["id"] for row in preds] != expected:
                raise ValueError("missing or reordered predictions")
            for suite in SUITES:
                bundle = out / suite
                for policy, ensure in POLICIES.items():
                    prefix = f"{suite}/{policy}/"
                    path = bundle / f"{key}-{policy}.jsonl"
                    write_jsonl(
                        path, (dict(r, id=r["id"][len(prefix) :]) for r in preds if r["id"].startswith(prefix))
                    )
                    result = evaluate(
                        SimpleNamespace(
                            bundle=bundle,
                            plan=bundle / f"{policy}.jsonl",
                            predictions=path,
                            details=bundle / f"ledger-{key}-{policy}.jsonl",
                            split="challenge",
                            features=True,
                            ensure_change=ensure,
                        )
                    )
                    summary[prefix + key] = result
                    logging.info("%s %s", prefix + key, result["metrics"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def run(out):
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - keep scoring offline

    adapter = snapshot_download(
        "sdivyanshu90/specwitness-halo",
        revision="88b228883b3871100fb36e23dc8ea7c5316b7cfb",
        allow_patterns=["adapter*"],
        token=False,
    )
    for arm in ("base", "adapter"):
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            cmd = [
                sys.executable,
                "-m",
                "specwitness.halo",
                "predict",
                str(out / "prompts.jsonl"),
                str(out / f"{key}.jsonl"),
                "--seed",
                str(seed),
                "--batch-size",
                "32",
                "--max-new-tokens",
                "128",
                "--progress",
            ]
            if arm == "adapter":
                cmd.extend(["--adapter", adapter])
            with (out / f"usage-{key}.json").open("w") as f:
                subprocess.run(cmd, stdout=f, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=["prepare", "run", "score", "all"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    for stage in (prepare, run, score):
        if args.stage in (stage.__name__, "all"):
            stage(args.out)
