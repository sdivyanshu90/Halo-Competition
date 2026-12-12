"""One-GPU Halo run for publication-aware price histories."""

import argparse
import contextlib
import json
import logging
import os
import re
import runpy
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from bulletins import SEEDS, SWAP_SEEDS, histories, replay, split, swaps
from datasets import Dataset, DatasetDict
from huggingface_hub import snapshot_download

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"


def dataset(rows, placeholder=None):
    return Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": placeholder or row["answer"]},
                ]
            }
            for row in rows
        ]
    )


def scored(trainer, gold, base_arm):
    processor = trainer.processing_class
    tokenizer = getattr(processor, "tokenizer", processor)
    ds = trainer.eval_dataset
    if not hasattr(ds, "__len__") or len(ds) != len(gold):
        raise ValueError(f"expected {len(gold)} held-out rows, got {len(ds) if ds is not None else None}")
    model = trainer.model
    model.eval()
    letter_ids = {}
    for prefix in ("", " ", "\n"):
        ids = [tokenizer.encode(prefix + letter, add_special_tokens=False)[-1] for letter in "ABCD"]
        if len(set(ids)) == len(ids):
            for ix, id_ in enumerate(ids):
                letter_ids.setdefault(id_, ("ABCD"[ix], ids))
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
            assert letter == "ABCD"[0], (letter, full[-120:])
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
                    "predicted": "ABCD"[int(logits.argmax())],
                    "scores": logits.float().cpu().tolist(),
                }
            )
    if len({r["id"] for r in outputs}) != len(gold):
        raise ValueError("repeated evaluation case")
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test", "challenge", "swaps"], default="dev")
    parser.add_argument("--fresh-seeds", type=int, nargs="+")
    parser.add_argument("--steps", type=int, default=960)
    parser.add_argument("--train-worlds", type=int, default=128)
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--adapter")
    parser.add_argument("--revision")
    parser.add_argument("--retention", action="store_true", help="Run a separate general skill check on both arms")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp())
    ws = Path(os.environ.get("HALO_CHECKOUT", Path.cwd() if (Path.cwd() / "halo").is_dir() else "/workspace"))
    os.chdir(ws)
    sys.path.insert(0, str(ws))
    training = split("train", 73, args.train_worlds)
    seeds = args.fresh_seeds or (SWAP_SEEDS if args.split == "swaps" else SEEDS[args.split])
    fixed = set(SWAP_SEEDS) | {s for values in SEEDS.values() for s in values}
    if args.fresh_seeds and (not args.adapter or len(set(seeds)) != len(seeds) or set(seeds) & fixed):
        parser.error("use a saved adapter and seeds distinct from the published splits")
    if args.split == "swaps":
        held = [s for seed in seeds for s in swaps(seed, args.worlds)]
    else:
        held = [s for seed in seeds for s in histories(args.split, seed, args.worlds)]
    rows = [r for s in held for doc in s["notices"] for r in doc["spans"]]
    gold = {row["id"]: row for row in rows}
    if len({r["id"] for r in training + rows}) != len(training + rows):
        raise ValueError("duplicate case after stripping identifiers")
    for name, cases in (("train", training), (args.split, held)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cases))
    DatasetDict({"train": dataset(training), "test": dataset(rows, "A")}).save_to_disk(str(local / "data"))
    path = snapshot_download(
        MODEL,
        revision=REVISION,
        token=False,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model"],
    )
    cfg = yaml.safe_load((ws / "examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml").read_text())
    cfg.update(
        model_name_or_path=path,
        dataset=[str(local / "data")],
        test_size=None,
        eval_strategy="no",
        report_to="none",
        save_only_model=True,
        save_strategy="steps",
        save_steps=args.steps,
        max_steps=args.steps,
        packing=False,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        max_length=512,
        gradient_checkpointing=False,
        seed=73,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        output_dir=str(out / "adapter"),
        logging_steps=10,
        lora_r=16,
        lora_alpha=32,
        learning_rate=0.00018,
        warmup_steps=min(24, args.steps // 8),
        expert_parallel_size=1,
        moe_balancing="none",
        fp32_grad_reduce=False,
        merge_expert_lora_on_save=False,
        use_liger_kernel=False,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
    )
    config = out / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    original = DistributedSFTTrainer.train

    def measure(self, *a, **kw):
        base = scored(self, gold, True)
        (out / "base.json").write_text(json.dumps(base))
        if args.adapter:
            from peft import get_peft_model_state_dict, set_peft_model_state_dict  # noqa: PLC0415
            from safetensors.torch import load_file  # noqa: PLC0415

            root = Path(args.adapter)
            if not root.is_dir():
                root = Path(
                    snapshot_download(args.adapter, revision=args.revision, allow_patterns=["adapter*"], token=False)
                )
            weights = load_file(str(root / "adapter_model.safetensors"))
            set_peft_model_state_dict(self.model, weights)
            loaded = get_peft_model_state_dict(self.model)
            if set(loaded) != set(weights) or any(
                not torch.equal(t.cpu(), weights[k].to(t.dtype)) for k, t in loaded.items()
            ):
                raise ValueError("Adapter reload failed")
            result = None
        else:
            self.model.train()
            result = original(self, *a, **kw)
        chosen = scored(self, gold, False)
        record = {
            "split": args.split,
            "revision": REVISION,
            "model": MODEL,
            "steps": args.steps,
            "train_worlds": args.train_worlds,
            "worlds": args.worlds,
            "base": base,
            "adapter": chosen,
        }
        if args.fresh_seeds:
            record["fresh_seeds"] = args.fresh_seeds
        for arm in ("base", "adapter"):
            scores = {r["id"]: r["scores"] for r in record[arm]}
            decisions = [replay(h, scores) for h in held]
            count = sum(
                pred == q["winner"]
                for story, answers in zip(held, decisions, strict=True)
                for q, pred in zip(story["queries"], answers, strict=True)
            )
            record[f"{arm}_decisions"] = decisions
            logging.info("SCORES %s %d/%d", arm, count, len(held) * 6)
        (out / "result.json").write_text(json.dumps(record, indent=2))
        if args.retention:
            import retention  # noqa: PLC0415 - optional offline control

            retention.run(self.model, self.processing_class, out / "retention.json")
        if args.adapter:
            raise SystemExit(0)
        return result

    DistributedSFTTrainer.train = measure
    script = ws / "scripts/training/sft.py"
    sys.argv = [str(script), str(config)]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
