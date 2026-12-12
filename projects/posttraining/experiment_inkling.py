"""Use the native Halo SFT trainer and score disjoint paired cases with its own collator."""

import argparse
import base64
import contextlib
import hashlib
import importlib
import io
import json
import logging
import os
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict, Image, Sequence
from huggingface_hub import snapshot_download
from PIL import Image as PillowImage
from tasks import CHOICES, SEEDS, split

FAMILIES = {
    "gpt": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee", "gptoss/gptoss-20b-multinode-ep.yaml"),
    "inkling": (
        "thinkingmachines/Inkling-2-Mini",
        "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        "inkling2/inkling2-mini-1gpu-lora.yaml",
    ),
    "muse": (
        "meta-models/Muse-Glimmer-30B",
        "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml",
    ),
}


def persist(rows, path):
    with path.open("w") as f:
        for row in rows:
            pics = []
            for pic in row["images"]:
                b = io.BytesIO()
                pic.save(b, format="PNG")
                pics.append(base64.b64encode(b.getvalue()).decode())
            print(json.dumps({**row, "images": pics}), file=f)


def as_dataset(rows, placeholder=None):
    data = [
        {
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": placeholder or r["answer"]},
            ]
        }
        for r in rows
    ]
    if rows[0]["images"]:
        for obj, row in zip(data, rows, strict=True):
            obj["images"] = row["images"]
        return Dataset.from_list(data).cast_column("images", Sequence(Image()))
    return Dataset.from_list(data)


def scored(trainer, family, gold, base_arm, choices):
    processor = trainer.processing_class
    tokenizer = getattr(processor, "tokenizer", processor)
    ds = trainer.eval_dataset
    if not hasattr(ds, "__len__") or len(ds) != len(gold):
        raise ValueError(f"expected {len(gold)} held-out rows, got {len(ds) if ds is not None else None}")
    model = trainer.model
    model.eval()
    letter_ids = {}
    for prefix in ("", " ", "\n"):
        ids = [tokenizer.encode(prefix + letter, add_special_tokens=False)[-1] for letter in choices]
        if len(set(ids)) == len(ids):
            for ix, id_ in enumerate(ids):
                letter_ids.setdefault(id_, (choices[ix], ids))
    outputs = []
    # Logits preceding the answer are causally independent of the answer and later tokens.
    cm = model.disable_adapter() if base_arm else contextlib.nullcontext()
    with cm, torch.inference_mode():
        for i in range(len(ds)):
            x = trainer._prepare_inputs(trainer.data_collator([ds[i]]))
            ids = x["input_ids"][0].tolist()
            full = tokenizer.decode(ids, skip_special_tokens=False)
            ident = re.search(r"Case ([a-f0-9]{12})", full).group(1)
            if ident not in gold:
                raise ValueError("unexpected evaluation ID")
            labels = x.pop("labels")[0].tolist()
            pos = next(j for j in range(len(ids) - 1, 0, -1) if labels[j] != -100 and ids[j] in letter_ids)
            letter, allowed = letter_ids[ids[pos]]
            assert letter == choices[0], (letter, full[-120:])
            if family == "muse" and not any("pixel" in k for k in x):
                raise ValueError("missing visual input")
            for key in ("num_items_in_batch", "loss_weights"):
                x.pop(key, None)
            logits = model(**x, use_cache=False).logits[0, pos - 1, allowed]
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite label scores")
            outputs.append(
                {
                    "id": ident,
                    "seed": gold[ident]["seed"],
                    "group": gold[ident]["group"],
                    "expected": gold[ident]["answer"],
                    "predicted": choices[int(logits.argmax())],
                }
            )
    if len({r["id"] for r in outputs}) != len(gold):
        raise ValueError("repeated evaluation case")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--suite", choices=["original", "v2", "slots"], default="original")
    parser.add_argument("--split", choices=["test", "dev", "challenge", "disjoint"], default="test")
    parser.add_argument("--train-worlds", type=int, default=96)
    parser.add_argument("--adapter", help="Evaluate a saved adapter instead of training")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--fresh-seeds", type=int, nargs="+")
    parser.add_argument(
        "--mixed-order", action="store_true", help="Expose Inkling to three formula orders in training"
    )
    parser.add_argument("--vision-control", choices=["normal", "swapped", "blank"], default="normal")
    parser.add_argument("--retention", action="store_true", help="Run a separate general skill check on both arms")
    args = parser.parse_args()
    if args.split == "disjoint" and (args.suite != "slots" or not args.adapter or not args.mixed_order):
        parser.error("use the frozen mixed-order adapter for the disjoint comparison")
    if args.mixed_order and args.suite != "slots":
        parser.error("--mixed-order requires --suite slots")
    if args.fresh_seeds and (not args.adapter or args.suite != "slots"):
        parser.error("fresh seeds require a frozen patch adapter")
    family = args.family
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    local = Path(tempfile.mkdtemp())
    ws = Path(
        os.environ.get(
            "HALO_CHECKOUT", Path.cwd() if (Path.cwd() / "scripts/training/sft.py").is_file() else "/workspace"
        )
    )
    os.chdir(ws)
    sys.path.insert(0, str(ws))
    model, rev, recipe = FAMILIES[family]
    if min(args.worlds, args.train_worlds, args.steps) < 1:
        parser.error("Positive group and step counts are required")
    choices = CHOICES[family]
    if args.suite in ("v2", "slots"):
        module = {"muse": "routes", "gpt": "invoices", "inkling": "transfer"}[family]
        if args.suite == "slots":
            if family != "inkling":
                parser.error("slots requires Inkling")
            module = "slots"
        if not Path(__file__).with_name(module + ".py").exists():
            parser.error("Use the public branch for the selected model family")
        benchmark = importlib.import_module(module)
        choices = getattr(benchmark, "DIGITS", choices)
        train = benchmark.split("train", 73, args.train_worlds, **({"mixed": True} if args.mixed_order else {}))
        seeds = args.fresh_seeds or (
            benchmark.STRICT_SEEDS if args.split == "disjoint" else benchmark.SEEDS[args.split]
        )
        if args.fresh_seeds:
            fixed = {73, *benchmark.STRICT_SEEDS} | {s for values in benchmark.SEEDS.values() for s in values}
            if fixed & set(seeds) or len(seeds) != len(set(seeds)):
                parser.error("use different seeds from all published splits")
        if args.split == "disjoint":
            test = benchmark.disjoint(train, args.worlds, seeds)
        else:
            test = [r for seed in seeds for r in benchmark.split(args.split, seed, args.worlds)]

        def key(row):
            return (
                row["prompt"].split(". ", 1)[1],
                tuple(hashlib.sha256(pic.tobytes()).digest() for pic in row["images"]),
            )

        train_inputs = {key(r) for r in train}
        test_inputs = {key(r) for r in test}
        if len(train_inputs) != len(train) or len(test_inputs) != len(test) or train_inputs & test_inputs:
            raise ValueError("Duplicate input after removing case identifiers")
    else:
        if args.split != "test":
            parser.error("The original protocol has no development split")
        train = split(family, 73, args.train_worlds)
        seeds = SEEDS if family == "inkling" else [10711, 20717, 30727]
        test = [r for seed in seeds for r in split(family, seed, args.worlds)]
    if args.vision_control != "normal":
        if family != "muse" or not args.adapter:
            raise ValueError("image controls require a trained Muse adapter")

        for case in test:
            if args.vision_control == "swapped":
                case["images"] = case["images"][::-1]
            else:
                case["images"] = [PillowImage.new("RGB", img.size, "white") for img in case["images"]]
    gold = {r["id"]: r for r in test}
    assert len(gold) == len(test) and not gold.keys() & {r["id"] for r in train}
    persist(train, out / "train.jsonl")
    persist(test, out / f"{args.split}.jsonl")
    DatasetDict({"train": as_dataset(train), "test": as_dataset(test, choices[0])}).save_to_disk(str(local / "data"))
    model_path = snapshot_download(
        model, revision=rev, token=False, max_workers=2, ignore_patterns=["original/*", "*.bin", "*.gguf", "*.onnx"]
    )
    cfg = yaml.safe_load((ws / "examples/sft" / recipe).read_text())
    cfg.update(
        model_name_or_path=model_path,
        dataset=[str(local / "data")],
        test_size=None,
        eval_strategy="no",
        report_to="none",
        save_only_model=True,
        save_strategy="steps",
        save_steps=args.steps,
        max_steps=args.steps,
        packing=False,
        per_device_train_batch_size=1 if family == "muse" else 2,
        gradient_accumulation_steps=1,
        max_length=2048 if family == "muse" else 512,
        gradient_checkpointing=False,
        seed=73,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        output_dir=str(out / "adapter"),
        logging_steps=8,
        lora_r=8,
        lora_alpha=16,
        learning_rate=0.00025,
        warmup_steps=4,
        use_liger_kernel=False,
    )
    if family == "inkling" and args.suite == "v2":
        cfg.update(learning_rate=0.0002, per_device_train_batch_size=2, warmup_steps=12)
    if family == "inkling" and args.suite == "slots":
        cfg.update(learning_rate=0.00018, per_device_train_batch_size=2, warmup_steps=24, lora_r=16, lora_alpha=32)
    if family == "gpt":
        if args.suite == "v2":
            cfg.update(learning_rate=0.00012, warmup_steps=30, per_device_train_batch_size=4, lora_r=16, lora_alpha=32)
        cfg.update(
            expert_parallel_size=1,
            use_peft=True,
            lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
            if args.suite == "v2"
            else ["q_proj", "v_proj"],
            attn_implementation="eager",
        )
    if family == "muse":
        cfg["images_field"] = "images"
        cfg["lora_target_modules"] = (
            r".*(language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj|o_proj)|vision_tower\.layers\.\d+\.attn\.(q_proj|v_proj|proj))"
        )
        cfg["lora_r"] = 16
        cfg["lora_alpha"] = 32
    config = local / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    (out / "recipe.yaml").write_text(config.read_text())
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415 - use the selected checkout

    original = DistributedSFTTrainer.train

    def measure_and_train(self, *a, **kw):
        base = scored(self, family, gold, True, choices)
        (out / "base.json").write_text(json.dumps(base))
        if args.adapter:
            from peft import get_peft_model_state_dict, set_peft_model_state_dict  # noqa: PLC0415
            from safetensors.torch import load_file  # noqa: PLC0415

            adapter = Path(args.adapter)
            if not adapter.is_dir():
                adapter = Path(
                    snapshot_download(
                        args.adapter,
                        revision=args.adapter_revision,
                        token=False,
                        allow_patterns=["adapter_model.safetensors", "adapter_config.json"],
                    )
                )
            weights = load_file(str(adapter / "adapter_model.safetensors"))
            set_peft_model_state_dict(self.model, weights)
            loaded = get_peft_model_state_dict(self.model)
            if set(loaded) != set(weights) or any(
                not torch.equal(t.cpu(), weights[k].to(t.dtype)) for k, t in loaded.items()
            ):
                raise ValueError("Adapter reload did not restore the saved tensors")
            result = None
        else:
            self.model.train()
            result = original(self, *a, **kw)
        chosen = scored(self, family, gold, False, choices)
        record = {
            "suite": args.suite,
            "split": args.split,
            "control": args.vision_control,
            "train_worlds": args.train_worlds,
            "worlds": args.worlds,
            "base": base,
            "adapter": chosen,
            "model": model,
            "revision": rev,
            "steps": args.steps,
            "gpu": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
            ).strip(),
        }
        if args.suite == "slots":
            for arm in ("base", "adapter"):
                audit = benchmark.apply(test, record[arm])
                (out / f"{arm}-patches.json").write_text(json.dumps(audit, indent=2))
                logging.info("PATCH %s %s", arm, audit["counts"])
        if args.fresh_seeds:
            record["fresh_seeds"] = args.fresh_seeds
        if args.mixed_order:
            record["mixed_order"] = True
        (out / "result.json").write_text(json.dumps(record, indent=2))
        if args.retention:
            import retention  # noqa: PLC0415 - optional offline control

            retention.run(self.model, self.processing_class, out / "retention.json")
        logging.info(
            "SCORES base=%d adapter=%d total=%d",
            sum(r["expected"] == r["predicted"] for r in base),
            sum(r["expected"] == r["predicted"] for r in chosen),
            len(chosen),
        )
        if args.adapter:
            raise SystemExit(0)
        return result

    DistributedSFTTrainer.train = measure_and_train
    script = ws / "scripts/training/sft.py"
    sys.argv = [str(script), str(config)]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
