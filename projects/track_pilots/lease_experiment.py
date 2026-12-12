"""Train on saved review votes and measure the decision separately from JSON formatting."""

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
from transformers import AutoModelForMultimodalLM, AutoTokenizer, set_seed

from .cases import canonical
from .leases import ACTIONS, audit, cases, examples_for

GEMMA4 = {
    "e2b": ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"),
    "e4b": ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"),
    "12b": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
}


def save_jsonl(path, rows):
    path.write_text("".join(canonical(r) + "\n" for r in rows))


def train(base, out, steps, groups, contrast=False, *, rate=None, balanced=False, expanded=False):
    inputs = list(cases("train", groups, contrast=contrast, expanded=expanded))
    if len({r["prompt"] for r in inputs}) != len(inputs):
        raise ValueError("repeated training example")
    if balanced:
        # Preserve all safe retries and draw the same number of distinct examples for the other actions.
        bins = [[r for r in inputs if r["action"] == a] for a in ACTIONS]
        count = min(map(len, bins))
        rng = random.Random(7349)
        inputs = [r for bucket in bins for r in rng.sample(bucket, count)]
        if not count:
            raise ValueError("missing action")
    random.Random(73).shuffle(inputs)
    data = [
        {
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": canonical({"action": r["action"]})},
            ]
        }
        for r in inputs
    ]
    save_jsonl(out / "train.jsonl", data)
    template = {
        "model_name_or_path": base,
        "dataset": [str(out / "train.jsonl")],
        "conversation_field": "messages",
        "assistant_message_template": "<|turn>model\n",
        "pad_token": "<pad>",
        "test_size": None,
        "eval_strategy": "no",
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "attn_implementation": "sdpa",
        "packing": False,
        "max_length": 512,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_steps": steps,
        "learning_rate": rate or 0.00008,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(10, steps // 10),
        "save_steps": steps,
        "save_total_limit": 1,
        "save_strategy": "steps",
        "save_only_model": True,
        "output_dir": str(out / "adapter"),
        "logging_steps": 10,
        "report_to": "none",
        "dataset_num_proc": 1,
        "dataloader_num_workers": 0,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        "use_liger_kernel": False,
        "gradient_checkpointing": False,
        "seed": 73,
    }
    config = out / "recipe.yaml"
    config.write_text(yaml.safe_dump(template))
    trainer = Path(os.environ.get("HALO_CHECKOUT", Path.cwd())) / "scripts/training/sft.py"
    subprocess.run([sys.executable, str(trainer), str(config)], check=True)
    return out / f"adapter/checkpoint-{steps}"


def inputs_for(tokenizer, prompt):
    tokens = []
    for action in ACTIONS:
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": canonical({"action": action})},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        tokens.append(tokenizer.encode(text, add_special_tokens=False))
    for i, choices in enumerate(zip(*tokens, strict=False)):
        if len(set(choices)) > 1:
            if len(set(choices)) != len(ACTIONS):
                raise ValueError("actions need different first tokens")
            return tokens[0][:i], list(choices)
    raise ValueError("no action boundary")


def score(model, tokenizer, rows):
    out = []
    with torch.inference_mode():
        for i in range(0, len(rows), 24):
            batch = rows[i : i + 24]
            prompts, options = zip(*(inputs_for(tokenizer, r["prompt"]) for r in batch), strict=True)
            if any(o != options[0] for o in options):
                raise ValueError("action tokenization changed")
            inputs = tokenizer.pad({"input_ids": list(prompts)}, padding=True, return_tensors="pt").to("cuda")
            logits = model(**inputs, use_cache=False).logits[:, -1, options[0]]
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            for row, scores in zip(batch, logits.float().cpu().tolist(), strict=True):
                out.append(
                    {
                        "id": row["id"],
                        "prediction": ACTIONS[max(range(len(scores)), key=scores.__getitem__)],
                        "logits": scores,
                    }
                )
    return out


def free(model, tokenizer, rows):
    results = []
    set_seed(73)
    with torch.inference_mode():
        for i in range(0, len(rows), 24):
            batch = rows[i : i + 24]
            texts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True
                )
                for r in batch
            ]
            inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=32, pad_token_id=tokenizer.pad_token_id)
            raw = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            for row, text in zip(batch, raw, strict=True):
                pred = None
                try:
                    pairs = json.loads(text, object_pairs_hook=list)
                    if isinstance(pairs, list) and len(pairs) == 1 and isinstance(pairs[0], tuple):
                        key, value = pairs[0]
                        if key == "action" and value in ACTIONS:
                            pred = value
                except ValueError:
                    pass
                results.append({"id": row["id"], "raw": text, "prediction": pred})
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--train-groups", type=int, default=64)
    cli.add_argument("--steps", type=int, default=384)
    cli.add_argument("--split", choices=["test", "dev", "field", "challenge", "tickets"], default="dev")
    cli.add_argument("--groups", type=int, default=8)
    cli.add_argument("--adapter")
    cli.add_argument("--revision")
    cli.add_argument("--controls", action="store_true")
    cli.add_argument("--examples", action="store_true")
    cli.add_argument("--contrast", action="store_true")
    cli.add_argument("--balanced", action="store_true")
    cli.add_argument("--expanded", action="store_true")
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    cli.add_argument("--gemma4", choices=GEMMA4, default="e4b")
    cli.add_argument("--rate", type=float)
    args = cli.parse_args()
    if args.examples and not args.adapter:
        cli.error("use a frozen adapter to compare both arms with four examples")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    name, revision = GEMMA4[args.gemma4]
    base = snapshot_download(
        name,
        revision=revision,
        token=False,
        max_workers=2,
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"],
    )
    if args.adapter:
        adapter = Path(args.adapter)
        if not adapter.is_dir():
            adapter = Path(
                snapshot_download(args.adapter, revision=args.revision, token=False, allow_patterns=["adapter*"])
            )
    else:
        if args.split != "dev":
            cli.error("train on development only")
        adapter = train(
            base,
            out,
            args.steps,
            args.train_groups,
            args.contrast,
            rate=args.rate,
            balanced=args.balanced,
            expanded=args.expanded,
        )
    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
    # Gemma 4's audio encoder uses eager attention. Only the language path is exercised.
    backend = {"text_config": "sdpa", "audio_config": "eager"} if args.gemma4 in ("e2b", "e4b") else "sdpa"
    model = AutoModelForMultimodalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation=backend).to(
        "cuda"
    )
    results = {}
    for arm in ("base", "adapter"):
        if arm == "adapter":
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        for kind in ["choice", "free", "no-clock"] if args.controls else ["choice", "free"]:
            rows = list(cases(args.split, args.groups, clock=kind != "no-clock", fresh_seeds=args.fresh_seeds))
            if args.examples:
                rows = examples_for(rows, clock=kind != "no-clock")
            if arm == "base" and kind != "free":
                save_jsonl(out / f"{args.split}-{kind}.jsonl", rows)
            predictions = (free if kind == "free" else score)(model, tokenizer, rows)
            save_jsonl(out / f"{arm}-{kind}.jsonl", predictions)
            measurement = audit(rows, predictions)
            logging.info("SCORES %s %s %s", arm, kind, measurement)
            results[f"{arm}-{kind}"] = measurement
        if arm == "adapter" and args.controls:
            from .retention import run  # noqa: PLC0415 - optional screen

            run(model, tokenizer, out / "retention.json")
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
