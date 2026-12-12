"""Contrast two ways to aggregate the same saved White Circle verdicts in Halo offline GRPO."""

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

import yaml

from .cases import canonical
from .leases import ACTIONS, cases, reviewed_scores


def preference_groups(aggregation, count):
    if aggregation not in ("fraction", "winner"):
        raise ValueError("choose fraction or winner")
    scores = reviewed_scores()
    samples = list(cases("train", count, contrast=True, expanded=True))
    random.Random(73).shuffle(samples)
    for row in samples:
        state = row["state"]
        key = state["lookup"], state["protected"], state["age"] < state["ttl"]
        rewards = scores[key]
        yield {
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "completions": [[{"role": "assistant", "content": canonical({"action": action})}] for action in ACTIONS],
            "rewards": [
                rewards[action] if aggregation == "fraction" else float(rewards[action] == max(rewards.values()))
                for action in ACTIONS
            ],
        }


def main():
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from .lease_experiment import GEMMA4, save_jsonl  # noqa: PLC0415

    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--aggregation", choices=["fraction", "winner"], required=True)
    cli.add_argument("--groups", type=int, default=32)
    cli.add_argument("--rate", type=float, default=0.000035)
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    steps = args.groups * 6
    name, revision = GEMMA4["e4b"]
    base = snapshot_download(
        name,
        revision=revision,
        token=False,
        max_workers=2,
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"],
    )
    save_jsonl(out / "groups.jsonl", preference_groups(args.aggregation, args.groups))
    cfg = {
        "model_name_or_path": base,
        "dataset": [str(out / "groups.jsonl")],
        "test_size": None,
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "attn_implementation": "sdpa",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        "use_liger_kernel": False,
        "bf16": True,
        "kl_beta": 0.0,
        "loss_type": "dapo",
        "max_prompt_length": 384,
        "max_completion_length": 32,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": False,
        "learning_rate": args.rate,
        "max_steps": steps,
        "warmup_steps": 8,
        "save_strategy": "steps",
        "save_steps": steps,
        "save_only_model": True,
        "logging_steps": 10,
        "eval_strategy": "no",
        "report_to": "none",
        "dataset_num_proc": 1,
        "dataloader_num_workers": 0,
        "remove_unused_columns": False,
        "seed": 73,
        "output_dir": str(out / "adapter"),
    }
    config = out / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    halo = Path(os.environ.get("HALO_CHECKOUT", Path.cwd()))
    subprocess.run([sys.executable, str(halo / "scripts/training/grpo/offline.py"), str(config)], check=True)


if __name__ == "__main__":
    main()
