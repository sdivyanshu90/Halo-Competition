"""Train Ministral on ledger migrations and evaluate both arms on the same unseen feeds."""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

from .migration_check import clarification_first, report, validate
from .migrations import SPLITS, demonstrations, evaluation, generate, training

MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
REVISION = "e4cc03482199411cf0051723b3303e2c6a93c8b6"


def write(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def fit(args, base, turns):
    template = Path(__file__).parent / "configs/ministral-sft.yaml"
    config = yaml.safe_load(template.read_text())
    if config.pop("model_revision") != REVISION or config["model_name_or_path"] != MODEL:
        raise ValueError("wrong base recipe")
    config.update(
        model_name_or_path=base,
        dataset=[str(args.out / "train.jsonl")],
        output_dir=str(args.out / "adapter"),
        max_length=1280,
        max_steps=args.steps,
        save_steps=args.steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=args.rate,
        gradient_checkpointing=False,
        warmup_steps=min(12, args.steps // 10),
        test_size=None,
        dataset_num_proc=1,
        lora_r=16,
        lora_alpha=32,
        lora_target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        logging_steps=10,
        report_to="none",
    )
    config.pop("gradient_checkpointing_kwargs", None)
    write(args.out / "train.jsonl", turns)
    dest = args.out / "recipe.yaml"
    dest.write_text(yaml.safe_dump(config))
    source = Path(os.environ.get("HALO_CHECKOUT", Path.cwd())) / "scripts/training/sft.py"
    subprocess.run([sys.executable, str(source), str(dest)], check=True)
    return args.out / f"adapter/checkpoint-{args.steps}"


def dev_queries(model, tok, rows, examples=(), limit=512):
    set_seed(73)
    end = model.generation_config.eos_token_id
    stops = set(end if isinstance(end, list) else [end])
    predictions = []
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            texts = [
                tok.apply_chat_template(
                    [*examples, {"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True
                )
                for r in batch
            ]
            inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            width = inputs.input_ids.shape[1]
            ids = model.generate(**inputs, max_new_tokens=limit, do_sample=False, pad_token_id=tok.pad_token_id)[
                :, width:
            ].tolist()
            for r, seq, size in zip(batch, ids, inputs.attention_mask.sum(1).tolist(), strict=True):
                n = next((j + 1 for j, v in enumerate(seq) if v in stops), len(seq))
                predictions.append(
                    {
                        "id": r["id"],
                        "input_tokens": size,
                        "generated_tokens": n,
                        "raw": tok.decode(seq[:n], skip_special_tokens=True),
                    }
                )
    return predictions


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--train-groups", type=int, default=80)
    cli.add_argument("--groups", type=int, default=4)
    cli.add_argument("--rate", type=float, default=0.00010)
    cli.add_argument("--steps", type=int, default=120)
    cli.add_argument("--split", choices=SPLITS, default="dev")
    cli.add_argument("--adapter")
    cli.add_argument("--revision")
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    cli.add_argument("--examples", action="store_true")
    cli.add_argument(
        "--example-groups",
        type=int,
        default=256,
        help="Fixed demonstration bank size, independent of the training set",
    )
    cli.add_argument(
        "--guarded", action="store_true", help="Honor a zero-shot clarification before the three-shot answer"
    )
    cli.add_argument("--mixed", action="store_true")
    cli.add_argument("--varied", action="store_true", help="Vary legacy layouts and add unrelated training context")
    cli.add_argument("--enriched", action="store_true", help="Add alternate rule descriptions during training")
    cli.add_argument("--propose", action="store_true")
    cli.add_argument("--blind", action="store_true", help="Keep the deployed SQL out of all model messages")
    cli.add_argument("--limit", type=int, default=512)
    cli.add_argument("--retention", action="store_true")
    args = cli.parse_args()
    if args.guarded and not (args.examples and args.propose):
        cli.error("--guarded requires both --examples and --propose")
    if args.enriched and not (args.varied and args.mixed and args.propose):
        cli.error("--enriched requires --mixed --varied --propose")
    if not args.adapter and (args.split != "dev" or args.examples):
        cli.error("freeze a development checkpoint before evaluating")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    recipe = {
        "mixed": args.mixed,
        "propose": args.propose,
        "blind": args.blind,
        "varied": args.varied,
        "enriched": args.enriched,
    }
    rows = evaluation(args.split, args.groups, seeds=args.fresh_seeds, **recipe)
    turns = training(args.train_groups, **recipe)
    if {r["prompt"] for r in rows} & {s["messages"][0]["content"] for s in turns}:
        raise ValueError("training input in evaluation")
    write(args.out / "cases.jsonl", rows)
    logging.info("Cases: %s", validate(rows))
    if not args.adapter:
        logging.info("Training: %s", validate(list(generate("train", args.train_groups, **recipe))))
    base = snapshot_download(
        MODEL,
        revision=REVISION,
        token=False,
        max_workers=2,
        allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.safetensors"],
    )
    if not args.adapter:
        checkpoint = fit(args, base, turns)
    elif Path(args.adapter).is_dir():
        checkpoint = Path(args.adapter)
    else:
        checkpoint = snapshot_download(args.adapter, revision=args.revision, token=False, allow_patterns=["adapter*"])
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").to(
        "cuda"
    )
    examples = []
    if args.examples:
        # Use the same examples for every checkpoint, even after changing the training layouts.
        examples = demonstrations(args.example_groups, mixed=args.mixed, propose=args.propose, blind=args.blind)
        write(args.out / "examples.jsonl", examples)
    results = {}
    for arm in ("base", "adapter"):
        if arm == "adapter":
            model = PeftModel.from_pretrained(model, checkpoint)
        model.eval()
        predictions = dev_queries(model, tok, rows, examples, limit=args.limit)
        if args.guarded:
            zero = dev_queries(model, tok, rows, limit=args.limit)
            write(args.out / (arm + "-zero.jsonl"), zero)
            write(args.out / (arm + "-three.jsonl"), predictions)
            predictions = clarification_first(zero, predictions)
        write(args.out / (arm + ".jsonl"), predictions)
        audit = report(rows, predictions)
        write(args.out / (arm + "-audit.jsonl"), audit["details"])
        results[arm] = audit["scores"]
        logging.info("RESULT %s %s", arm, results[arm])
    if args.retention:
        from .retention import run  # noqa: PLC0415

        run(model, tok, args.out / "retention.json")
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
