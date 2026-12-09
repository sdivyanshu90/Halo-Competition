"""Prepare a short Halo SFT pilot from its family recipe and an SFT prompts.jsonl.

Run in the matching Halo environment with PyYAML. Prints the one-node training
command; the caller controls the GPU allocation and starts the command.
"""

import argparse
import json
import shlex
from pathlib import Path

import yaml

RECIPES = {
    "ft-inkling": ("inkling2/inkling2-mini-1gpu-lora.yaml", 1),
    "ft-meta": ("muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml", 1),
    "ft-nemotron": ("nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml", 8),
    "ft-gemma": ("gemma4/gemma4-26b-a4b-ultrachat-ep.yaml", 8),
    "ft-gpt-oss": ("gptoss/gptoss-20b-multinode-ep.yaml", 8),
}


def prepare(track, checkout, data, directory, steps):
    if steps < 1:
        raise ValueError("steps must be positive")
    recipe, gpu_count = RECIPES[track]
    checkout = checkout.resolve(strict=True)
    data = data.resolve(strict=True)
    config = yaml.safe_load((checkout / "examples/sft" / recipe).read_text())
    count = 0
    with data.open() as source:
        for line in source:
            row = json.loads(line)
            if row["messages"][-1]["role"] != "assistant":
                raise ValueError("generate the training file with --mode sft")
            count += 1
    if count < gpu_count:
        raise ValueError("need at least one training example per device")
    if track == "ft-gpt-oss":
        config.update(expert_parallel_size=8, ep_scope="node")
    config.update(
        dataset=[str(data)],
        conversation_field="messages",
        test_size=None,
        eval_strategy="no",
        report_to="none",
        max_steps=steps,
        save_strategy="steps",
        save_steps=steps,
        max_length=2048,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        warmup_steps=0,
        logging_steps=1,
        packing=False,
        output_dir=str((directory / "checkpoint").resolve()),
    )
    directory.mkdir(parents=True, exist_ok=False)
    path = directory.resolve() / "pilot.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return f"cd {shlex.quote(str(checkout))} && " + shlex.join(
        [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={gpu_count}",
            "scripts/training/sft.py",
            str(path),
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track", choices=RECIPES)
    p.add_argument("checkout", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--steps", type=int, default=2)
    args = p.parse_args()
    print(prepare(args.track, args.checkout, args.data, args.directory, args.steps))
