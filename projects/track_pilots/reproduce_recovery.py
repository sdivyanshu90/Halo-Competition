"""Train or evaluate the compact recovery adapter from a full Halo checkout.

Use the Halo environment and an account with access to google/gemma-3-270m-it.
Each command takes a fresh output directory. For example:

python -m projects.track_pilots.reproduce_recovery train /tmp/recovery-train
python -m projects.track_pilots.reproduce_recovery eval /tmp/recovery-base
python -m projects.track_pilots.reproduce_recovery eval /tmp/recovery-adapter --adapter /path/to/checkpoint-48
"""

import argparse
import subprocess
import sys
from pathlib import Path

from .compact_recovery import build
from .evaluate_recovery import evaluate

BASE = "google/gemma-3-270m-it"
REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"


def main():
    import yaml
    from huggingface_hub import snapshot_download

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("train", "eval", "train-wc", "train-oracle"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("--adapter")
    cli.add_argument(
        "--rewards", type=Path, help="locally scored Halo GRPO trajectory file"
    )
    args = cli.parse_args()
    if args.action in ("train-wc", "train-oracle"):
        if args.rewards is None or not args.rewards.is_file():
            cli.error(
                "GRPO training requires --rewards pointing to a local trajectory file"
            )
    elif args.rewards:
        cli.error("--rewards applies to GRPO training only")
    if args.adapter in ("base", BASE):
        args.adapter = None
    if args.action != "eval" and args.adapter:
        cli.error("--adapter applies to evaluation only")
    if args.action == "train" and not Path("scripts/training/sft.py").is_file():
        cli.error("train from a full Halo checkout")
    out = args.directory.resolve()
    if args.action in ("train-wc", "train-oracle"):
        from .recovery_grpo import train

        if not Path("scripts/training/grpo/offline.py").is_file():
            cli.error("train from a full Halo checkout")
        source = Path(__file__).resolve().parent
        out.mkdir(parents=True, exist_ok=False)
        base = snapshot_download(BASE, revision=REVISION)
        adapter = snapshot_download(
            "sdivyanshu90/effectledger-gemma-270m",
            revision="0ca2cfb092cb2408303a71d767d85b70608b28b2",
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
    base = snapshot_download(BASE, revision=REVISION)
    if args.action == "eval":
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
    subprocess.run(
        [sys.executable, "scripts/training/sft.py", str(resolved)], check=True
    )


if __name__ == "__main__":
    main()
