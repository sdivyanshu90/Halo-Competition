"""Read a directory of workflow PNGs. No source edges or target answers are loaded.

Run in the Halo image with --muse to compare the frozen adapter and base model.
With local --images and no --muse, only NumPy and Pillow are needed.
"""

import argparse
import hashlib
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import flow
import map_reader

SPACE = "sdivyanshu90/visualdelta-muse-halo"
EXPORTS = "4a464d78aefdca7e6935c0696ded1c878f61ad8a"
ADAPTER = "sdivyanshu90/visualdelta-muse-adapter"
WEIGHTS = "90e65e079d001e3756c8a4541742e9bcdfaa46dc"


def inputs(images=None):
    if images:
        return Path(images)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    path = (
        Path(
            snapshot_download(
                SPACE, repo_type="space", revision=EXPORTS, token=False, allow_patterns="exports/*.png", max_workers=4
            )
        )
        / "exports"
    )
    data = sorted(path.glob("*.png"))
    if len(data) != 96 or any(hashlib.sha256(f.read_bytes()).hexdigest() != f.stem for f in data):
        raise ValueError("missing or changed workflow inputs")
    return path


def infer(cases, output):
    # Keep heavyweight dependencies optional for CPU-only use of the screenshot reader.
    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    from datasets import DatasetDict  # noqa: PLC0415
    from experiment_muse import FAMILIES, as_dataset, scored  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from peft import get_peft_model_state_dict, set_peft_model_state_dict  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    workspace = Path(os.environ.get("HALO_CHECKOUT", Path.cwd())).resolve()
    sys.path.insert(0, str(workspace))
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    model, revision, _ = FAMILIES["muse"]
    train = flow.split("train", 73, 768)
    prior = {row["images"][0].tobytes() for row in train}
    if any(r["answer"] is not None or r["images"][0].tobytes() in prior for r in cases.values()):
        raise ValueError("only new, unlabelled connector images may be scored")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        data = DatasetDict({"train": as_dataset(train), "test": as_dataset(list(cases.values()), "A")})
        data.save_to_disk(str(work / "inputs"))
        root = Path(__file__).resolve().parent
        cfg = yaml.safe_load((root / "evidence/muse/flow/recipe.yaml").read_text())
        if cfg.pop("model_revision") != revision or cfg["model_name_or_path"] != model:
            raise ValueError("base revision differs from the training recipe")
        path = snapshot_download(
            model, revision=revision, token=False, ignore_patterns=["original/*", "*.bin", "*.gguf", "*.onnx"]
        )
        cfg.update(model_name_or_path=path, dataset=[str(work / "inputs")], output_dir=str(work / "scratch"))
        config = work / "replay.yaml"
        config.write_text(yaml.safe_dump(cfg))
        answers = {}

        def evaluate(trainer, *_args, **_kwargs):
            # Use the released, causal four-label readout and the original image collator.
            def arm(base):
                rows = scored(trainer, "muse", cases, base, "ABCD", None)
                return {r["id"]: r["predicted"] for r in rows}

            answers["base"] = arm(True)
            adapter = snapshot_download(
                ADAPTER,
                revision=WEIGHTS,
                token=False,
                allow_patterns=["adapter_model.safetensors", "adapter_config.json"],
            )
            weights = load_file(str(Path(adapter) / "adapter_model.safetensors"))
            set_peft_model_state_dict(trainer.model, weights)
            loaded = get_peft_model_state_dict(trainer.model)
            if set(loaded) != set(weights) or any(
                not torch.equal(t.cpu(), weights[k].to(t.dtype)) for k, t in loaded.items()
            ):
                raise ValueError("adapter tensors differ from the released weights")
            answers["adapter"] = arm(False)
            output.write_text(json.dumps(answers, indent=2, sort_keys=True) + "\n")
            raise SystemExit(0)

        train_entry = DistributedSFTTrainer.train
        argv = sys.argv
        script = workspace / "scripts/training/sft.py"
        try:
            DistributedSFTTrainer.train = evaluate
            sys.argv = [str(script), str(config)]
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            if exc.code != 0 or "adapter" not in answers:
                raise
        finally:
            DistributedSFTTrainer.train = train_entry
            sys.argv = argv
        if set(answers) != {"base", "adapter"}:
            raise RuntimeError("evaluation callback did not run")
        return answers


def predictions(boards, cases, answers):
    if any((set(values) != set(cases) or not set(values.values()) <= set("ABCD")) for values in answers.values()):
        raise ValueError("incomplete model comparison")
    empty = {key for key, row in cases.items() if map_reader.blank(row["images"][0])}
    arms = {"geometry": {key: map_reader.endpoints(row["images"][0]) for key, row in cases.items()}}
    for name, raw in answers.items():
        arms[name] = {key: ("D" if key in empty else val) for key, val in raw.items()}
        arms[name + "_raw"] = raw
    reports = {}
    for key, board in boards.items():
        record = {"boxes": board["boxes"], "contacts": board["contacts"], "refs": board["refs"], "size": board["size"]}
        for arm, values in arms.items():
            labels = [values[k] for k in board["refs"]]
            record[arm] = {"labels": labels, "proof": flow.certificate(flow.edges(board["contacts"], labels))}
        reports[key] = record
    return reports


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--images", type=Path, help="Default is the pinned set of Graphviz exports.")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--muse", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    boards, cases = map_reader.read(inputs(args.images))
    replies = infer(cases, args.out.resolve() / "responses.json") if args.muse else {}
    report = predictions(boards, cases, replies)
    (args.out / "proofs.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(f"{len(boards)} maps and {len(cases)} distinct connector images\n")


if __name__ == "__main__":
    main()
