"""Train and score a Qwen assertion writer in an unmodified Halo checkout."""

import argparse
import json
import logging
import os
import random
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .fork_report import aggregate
from .forks import CONFIRM, messages, panels, question, rename, target

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def write(p, rows):
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def fitting(n, single, varied=False, relative=False):
    items = list(panels("train", n * 4 if single else n, single=single, varied=varied))
    if len(items) != n * 4 or len({question(r) for r in items}) != len(items):
        raise ValueError("duplicate training prompt")
    random.Random(73).shuffle(items)
    return [{"messages": messages(r, train=True, relative=relative)} for r in items]


def train(args, base, rows):
    config = args.out / "recipe.yaml"
    settings = {
        "model_name_or_path": base,
        "dataset": [str(args.out / "train.jsonl")],
        "conversation_field": "messages",
        "train_on_completions_only": True,
        "assistant_message_template": "<|im_start|>assistant\n",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "bf16": True,
        "attn_implementation": "sdpa",
        "max_length": 768,
        "packing": False,
        "dataset_num_proc": 1,
        "dataloader_num_workers": 0,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": False,
        "learning_rate": args.rate,
        "warmup_steps": 12,
        "max_steps": args.steps,
        "lr_scheduler_type": "cosine",
        "test_size": None,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": args.steps,
        "save_only_model": True,
        "logging_steps": 10,
        "report_to": "none",
        "use_liger_kernel": False,
        "output_dir": str(args.out / "adapter"),
        "seed": 73,
    }
    write(args.out / "train.jsonl", rows)
    config.write_text(yaml.safe_dump(settings))
    path = Path(os.environ.get("HALO_CHECKOUT", Path.cwd())) / "scripts/training/sft.py"
    subprocess.run([sys.executable, str(path), str(config)], check=True)
    return args.out / f"adapter/checkpoint-{args.steps}"


def generate(model, tok, prompts):
    set_seed(73)
    predicted = []
    with torch.inference_mode():
        for i in range(0, len(prompts), 32):
            batch = prompts[i : i + 32]
            texts = [tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True) for p in batch]
            inp = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            ids = model.generate(**inp, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
            stops = model.generation_config.eos_token_id
            stops = set(stops if isinstance(stops, list) else [stops])
            for p, seq, length in zip(
                batch, ids[:, inp.input_ids.shape[1] :].tolist(), inp.attention_mask.sum(1).tolist(), strict=True
            ):
                count = next((j + 1 for j, value in enumerate(seq) if value in stops), len(seq))
                predicted.append(
                    {
                        "id": p["id"],
                        "raw": tok.decode(seq[:count], skip_special_tokens=True),
                        "input_tokens": length,
                        "generated_tokens": count,
                    }
                )
    return predicted


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--split", choices=["dev", "shadow", "test", "memo", "field", "all", "confirm", "desk"], default="dev"
    )
    cli.add_argument("--rename", action="store_true")
    cli.add_argument("--train-groups", type=int, default=384)
    cli.add_argument("--steps", type=int, default=384)
    cli.add_argument("--rate", type=float, default=0.00012)
    cli.add_argument("--groups", type=int, default=12)
    cli.add_argument("--single", action="store_true")
    cli.add_argument("--varied", action="store_true")
    cli.add_argument("--relative", action="store_true")
    cli.add_argument("--adapter")
    cli.add_argument("--revision")
    cli.add_argument("--omit", action="store_true")
    cli.add_argument("--previous", action="store_true")
    cli.add_argument("--examples", action="store_true")
    cli.add_argument("--retention", action="store_true")
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    args = cli.parse_args()
    if not args.adapter and (args.split != "dev" or args.omit or args.examples or args.previous or args.rename):
        cli.error("a frozen checkpoint is required for evaluation")
    if sum((args.omit, args.examples, args.previous)) > 1:
        cli.error("choose a single control")
    if args.fresh_seeds and args.split in ("all", "confirm"):
        cli.error("provide distinct fresh seeds to one split at a time")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    training = fitting(args.train_groups, args.single, args.varied, args.relative)
    parts = ["test", "memo", "field"] if args.split in ("all", "confirm") else [args.split]
    rows = [
        r
        for part in parts
        for r in panels(part, args.groups, seeds=CONFIRM[part] if args.split == "confirm" else args.fresh_seeds)
    ]
    if args.rename:
        rows = [rename(r) for r in rows]
    held = {question(r, relative=args.relative) for r in rows}
    if len(held) != len(rows) or held.intersection(item["messages"][1]["content"] for item in training):
        raise ValueError("duplicate held-out case")
    prompts = []
    for row in rows:
        msg = messages(row, omit=args.omit, previous=args.previous, relative=args.relative)
        if args.examples:
            msg = [msg[0], *training[0]["messages"][1:], *training[1]["messages"][1:], msg[1]]
        prompts.append({"id": row["id"], "messages": msg})
    write(args.out / "prompts.jsonl", prompts)
    write(args.out / "cases.jsonl", rows)
    base = snapshot_download(
        MODEL,
        revision=REVISION,
        max_workers=2,
        token=False,
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"],
    )
    if not args.adapter:
        checkpoint = train(args, base, training)
    elif Path(args.adapter).is_dir():
        checkpoint = Path(args.adapter)
    else:
        checkpoint = snapshot_download(args.adapter, revision=args.revision, allow_patterns=["adapter*"], token=False)
    tok = AutoTokenizer.from_pretrained(base, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    recorded = {}
    for arm in ("base", "adapter"):
        if arm == "adapter":
            model = PeftModel.from_pretrained(model, checkpoint)
        model.eval()
        pred = generate(model, tok, prompts)
        recorded[arm] = pred
        write(args.out / f"{arm}.jsonl", pred)
        exact = 0
        for item, row in zip(pred, rows, strict=True):
            try:
                exact += json.loads(item["raw"]) == target(row)
            except ValueError:
                continue
        logging.info("%s exact JSON %d/%d", arm, exact, len(rows))
    if args.retention:
        from .retention import run  # noqa: PLC0415

        run(model, tok, args.out / "retention.json")
    scores = aggregate(rows, recorded)
    (args.out / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")
    logging.info("Decisions on executed programs %s", scores["total"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
