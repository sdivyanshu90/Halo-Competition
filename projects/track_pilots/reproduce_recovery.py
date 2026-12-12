"""Train or evaluate the compact recovery adapter from a full Halo checkout.

Use the Halo environment. Gemma terms apply to the base and the derivative.
Each command takes a fresh output directory. For example:

python -m projects.track_pilots.reproduce_recovery train /tmp/recovery-train
python -m projects.track_pilots.reproduce_recovery eval /tmp/recovery-base
python -m projects.track_pilots.reproduce_recovery eval /tmp/recovery-adapter --adapter /path/to/checkpoint-48
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from .compact_recovery import build
from .evaluate_recovery import evaluate

BASE = "google/gemma-3-270m-it"
REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"

# File hashes come from Google's original revision above. Only these nine
# model inputs are needed. The download source does not supply Python code.
PUBLIC_BASE = "daniel-dona/gemma-3-270m-it"
PUBLIC_REVISION = "99073d6b6edb0e298d163f964ec2b9d970b3408d"
CHECKPOINT = "sdivyanshu90/effectledger-gemma-270m"
CHECKPOINT_REVISION = "0ca2cfb092cb2408303a71d767d85b70608b28b2"
EXPECTED = {
    "added_tokens.json": "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946",
    "chat_template.jinja": "7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
    "config.json": "8983343e5bfbf8e336d222a522a1d781443491e9de2d081b8856f8fd26ab6046",
    "generation_config.json": "f3d7bb125d6b8751b8fc57c7155c10d6716ebe5a64900a27f56ca236c1c0c241",
    "model.safetensors": "700b710a9a99c295ed546647aa81cacf9f81f4c573ea2be613a0e2517a44afab",
    "special_tokens_map.json": "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397",
    "tokenizer.json": "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c",
    "tokenizer.model": "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c",
    "tokenizer_config.json": "94b03056ec5831e9021c3e3fe9db682778c4f2d081c4188f1fcb8b90541cf1cf",
}


def verified_base():
    """Check the public snapshot against the original Gemma model inputs."""
    root = snapshot_download(PUBLIC_BASE, revision=PUBLIC_REVISION, token=False, allow_patterns=list(EXPECTED))
    for name, digest in EXPECTED.items():
        with (Path(root) / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected content in {name} for {BASE}@{REVISION}")
    return root


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("train", "eval", "train-wc", "train-oracle"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("--adapter")
    cli.add_argument("--rewards", type=Path, help="locally scored Halo GRPO trajectory file")
    args = cli.parse_args()
    if args.action in ("train-wc", "train-oracle"):
        if args.rewards is None or not args.rewards.is_file():
            cli.error("GRPO training requires --rewards pointing to a local trajectory file")
    elif args.rewards:
        cli.error("--rewards applies to GRPO training only")
    if args.adapter in ("base", BASE, PUBLIC_BASE):
        args.adapter = None
    if args.action != "eval" and args.adapter:
        cli.error("--adapter applies to evaluation only")
    if args.action == "train" and not Path("scripts/training/sft.py").is_file():
        cli.error("train from a full Halo checkout")
    out = args.directory.resolve()
    if args.action in ("train-wc", "train-oracle"):
        from .recovery_grpo import train  # noqa: PLC0415 - the evaluation snapshot omits GRPO

        if not Path("scripts/training/grpo/offline.py").is_file():
            cli.error("train from a full Halo checkout")
        source = Path(__file__).resolve().parent
        out.mkdir(parents=True, exist_ok=False)
        base = verified_base()
        adapter = snapshot_download(
            CHECKPOINT,
            revision=CHECKPOINT_REVISION,
            token=False,
        )
        config = yaml.safe_load((source / "recovery-grpo.yaml").read_text())
        config.update(
            model_name_or_path=base,
            dataset=[str(args.rewards.resolve())],
            output_dir=str(out / "checkpoint"),
        )
        resolved = out / "resolved.yaml"
        resolved.write_text(yaml.safe_dump(config, sort_keys=False))
        train(Path.cwd(), resolved, Path(adapter))
        return
    build(out)
    base = verified_base()
    if args.action == "eval":
        if args.adapter == CHECKPOINT:
            args.adapter = snapshot_download(
                CHECKPOINT,
                revision=CHECKPOINT_REVISION,
                token=False,
                allow_patterns=["adapter_model.safetensors", "adapter_config.json"],
            )
        evaluate(
            base,
            args.adapter,
            out / "test.jsonl",
            out / "predictions.jsonl",
            [73, 193, 911],
            2,
        )
        return
    config = yaml.safe_load((out / "train.yaml").read_text())
    config.update(
        model_name_or_path=base,
        dataset=[str(out / "train.jsonl")],
        output_dir=str(out / "checkpoint"),
    )
    resolved = out / "resolved.yaml"
    resolved.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run([sys.executable, "scripts/training/sft.py", str(resolved)], check=True)


if __name__ == "__main__":
    main()
