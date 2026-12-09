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
    cli.add_argument("action", choices=("train", "eval"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("--adapter")
    args = cli.parse_args()
    if args.adapter in ("base", BASE):
        args.adapter = None
    if args.action == "train" and args.adapter:
        cli.error("--adapter applies to evaluation only")
    if args.action == "train" and not Path("scripts/training/sft.py").is_file():
        cli.error("train from a full Halo checkout")
    out = args.directory.resolve()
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
