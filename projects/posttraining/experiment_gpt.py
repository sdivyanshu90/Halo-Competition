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


def scored(trainer, family, gold, base_arm, choices, project, *, confidence=False):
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
            if isinstance(gold[ident].get("field"), int) and gold[ident]["field"] == 1:
                logits = logits[:2]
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
            if confidence:
                outputs[-1]["choice_probability"] = float(torch.softmax(logits.float(), dim=0).max())
            if project:
                row = gold[ident]
                record = outputs[-1]
                record.update(choice_expected=record["expected"], choice_predicted=record["predicted"])
                record["predicted"] = project(row, record["choice_predicted"])
                record["expected"] = row["decision"]
                if project(row, record["choice_expected"]) != record["expected"]:
                    raise ValueError("Inconsistent reference decision")
    if len({r["id"] for r in outputs}) != len(gold):
        raise ValueError("repeated evaluation case")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument(
        "--suite",
        choices=["original", "v2", "polarity", "contrast", "probes", "routing", "binding"],
        default="original",
    )
    parser.add_argument("--split", choices=["test", "dev", "challenge", "field", "audit"], default="test")
    parser.add_argument("--fresh-seeds", type=int, nargs="+")
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--train-worlds", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, help="Override the SFT rate in development trials")
    parser.add_argument("--adapter", help="Evaluate a saved adapter instead of training")
    parser.add_argument("--adapter-revision")
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument(
        "--fresh-clauses", action="store_true", help="Audit the frozen V2 parser on new contract language"
    )
    audit.add_argument("--action-clauses", choices=["raw", "factored"], help="Audit explicit invoice actions")
    parser.add_argument("--vision-control", choices=["normal", "swapped", "blank"], default="normal")
    parser.add_argument("--retention", action="store_true", help="Run a separate general skill check on both arms")
    args = parser.parse_args()
    family = args.family
    if args.fresh_seeds and args.split == "audit":
        parser.error("select one generator among test, challenge and field when requesting new seeds")
    if (args.fresh_seeds or args.few_shot or args.split in ("field", "audit")) and not (
        args.suite == "routing" and args.adapter
    ):
        parser.error("new seeds, the field split and demonstrations require a frozen routing adapter")
    if (args.fresh_clauses or args.action_clauses) and not (
        family == "gpt" and args.suite == "v2" and args.split == "test" and args.adapter
    ):
        parser.error("Clause audits require the frozen GPT v2 adapter and the test split")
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
    project = None
    if args.suite != "original":
        module = {"muse": "routes", "gpt": "invoices", "inkling": "transfer"}[family]
        if args.suite in ("polarity", "contrast", "probes", "routing", "binding"):
            if family != "gpt" or (args.split == "challenge" and args.suite not in ("routing", "binding")):
                parser.error("The polarity protocol supports GPT dev or test")
            module = args.suite
        if not Path(__file__).with_name(module + ".py").exists():
            parser.error("Use the public branch for the selected model family")
        if family == "inkling" and (not args.adapter or args.split != "test"):
            parser.error("The Inkling transfer split requires a frozen adapter")
        benchmark = importlib.import_module(module)
        choices = "ABCD"
        project = getattr(benchmark, "decision", None)
        train = benchmark.split("train", 73, args.train_worlds)
        evaluation = benchmark
        if args.fresh_clauses:
            evaluation = importlib.import_module("polarity")
        elif args.action_clauses:
            evaluation = importlib.import_module("actions")
        seeds = args.fresh_seeds or evaluation.SEEDS[args.split]
        if args.fresh_seeds:
            fixed = {s for values in evaluation.SEEDS.values() for s in values}
            if set(seeds) & fixed or len(set(seeds)) != len(seeds):
                parser.error("provide new seeds that differ from one another and from the published seeds")
        test = [r for seed in seeds for r in evaluation.split(args.split, seed, args.worlds)]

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
    decompose = args.suite in ("probes", "routing", "binding") or args.action_clauses == "factored"
    if decompose:
        persist(test, out / "invoices.jsonl")
        invoices = test
        if args.suite in ("probes", "routing", "binding"):
            train = benchmark.questions(train)
            choices = "YN" if args.suite == "probes" else "ABCD"
        test = evaluation.questions(test)
        if args.few_shot:
            test = list(evaluation.few_shot(train, test))
        project = None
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
        max_length=2048 if family == "muse" else (1024 if args.few_shot else 512),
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
    if family == "gpt":
        if args.suite != "original":
            cfg.update(learning_rate=0.00025, warmup_steps=4, per_device_train_batch_size=4)
        cfg.update(
            expert_parallel_size=1,
            use_peft=True,
            lora_target_modules=["q_proj", "v_proj"],
            attn_implementation="eager",
        )
        if args.suite in ("routing", "binding"):
            cfg.update(
                reset_sinks=False,
                lora_r=32,
                lora_alpha=64,
                warmup_steps=40,
                lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
    if family == "muse":
        if args.suite == "v2":
            cfg.update(learning_rate=0.0001, warmup_steps=25)
        cfg["images_field"] = "images"
        cfg["lora_target_modules"] = (
            r".*(language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj|o_proj)|vision_tower\.layers\.\d+\.attn\.(q_proj|v_proj|proj))"
        )
        cfg["lora_r"] = 16
        cfg["lora_alpha"] = 32
    if args.learning_rate is not None:
        if not 0.0 < args.learning_rate < 1.0:
            parser.error("Expected a learning rate between zero and one")
        cfg["learning_rate"] = args.learning_rate
    config = local / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    (out / "recipe.yaml").write_text(config.read_text())
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415 - use the selected checkout

    original = DistributedSFTTrainer.train

    def measure_and_train(self, *a, **kw):
        if args.suite in ("binding", "routing"):
            from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks  # noqa: PLC0415

            if not has_live_attention_sinks(self.model):
                raise ValueError("the comparison requires pretrained attention sinks in both arms")
        confidence = args.fresh_clauses or args.suite == "routing"
        base = scored(self, family, gold, True, choices, project, confidence=confidence)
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
        chosen = scored(self, family, gold, False, choices, project, confidence=confidence)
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
        if args.fresh_seeds:
            record["fresh_seeds"] = args.fresh_seeds
        if args.few_shot:
            record["demonstrations_per_field"] = 4
        if args.fresh_clauses:
            record["split"] = "fresh"
            record["review_below_probability"] = 0.95
        if args.action_clauses:
            record["split"] = "actions-" + args.action_clauses
        if decompose:
            record["probes"] = {"base": base, "adapter": chosen}
            base = record["base"] = evaluation.decode(invoices, base)
            chosen = record["adapter"] = evaluation.decode(invoices, chosen)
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
