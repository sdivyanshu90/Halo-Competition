"""Host-side SFT data checks and inference inside the official Halo image."""

import argparse
import json
from pathlib import Path
from time import monotonic

from .io import digest, read_rows, write_rows

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MARKER = "<|im_start|>assistant\n"


def token_stats(tokenizer, rows, context_limit, marker=MARKER):
    lengths = []
    completions = []
    for row in rows:
        messages = row["messages"]
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        if not prefix.endswith(marker) or not rendered.startswith(prefix):
            raise ValueError("unexpected chat template or completion prefix")
        tokens = tokenizer(rendered, add_special_tokens=False).input_ids
        prompt = tokenizer(prefix, add_special_tokens=False).input_ids
        if not len(prompt) < len(tokens) <= context_limit or tokens[:len(prompt)] != prompt:
            raise ValueError("completion token boundaries or max length failed")
        lengths.append(len(tokens))
        completions.append(len(tokens)-len(prompt))
    return {"rows": len(rows), "rendered_tokens": sum(lengths), "completion_tokens": sum(completions),
            "longest_row": max(lengths), "sha256": digest(rows)}


def model_settings(profile):
    if profile == "qwen":
        return MODEL, REVISION, MARKER
    import yaml
    config = yaml.safe_load((Path(__file__).parent / "configs/ministral-sft.yaml").read_text())
    return config["model_name_or_path"], config["model_revision"], config["assistant_message_template"]


def prepare(args):
    model_id, revision, marker = model_settings(args.profile)
    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    if args.output.exists():
        raise ValueError("dataset already exists")
    training = list(read_rows(args.train))
    if args.smoke_rows:
        training = training[:args.smoke_rows]
    validation = list(read_rows(args.validation))
    if not training or not validation:
        raise ValueError("empty training or validation split")
    if {digest(row) for row in training} & {digest(row) for row in validation}:
        raise ValueError("train and validation demonstrations overlap")
    tokenizer = (AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
                 if args.tokenizer_dir else AutoTokenizer.from_pretrained(model_id, revision=revision))
    splits = {"train": training, "validation": validation}
    stats = {name: token_stats(tokenizer, rows, args.max_length, marker) for name, rows in splits.items()}
    DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()}).save_to_disk(str(args.output))
    print(json.dumps({"model": model_id, "revision": revision, "splits": stats,
                      "local_tokenizer": bool(args.tokenizer_dir)}, indent=2))


def predict(args):
    model_id, revision, _ = model_settings(args.profile)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("this BF16 comparison requires a CUDA device")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    loader = AutoModelForCausalLM
    if args.profile == "ministral":
        from transformers import AutoModelForImageTextToText
        loader = AutoModelForImageTextToText
    model = loader.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    if args.adapter:
        from peft import PeftModel
        # This command evaluates the earlier 630-row study. The Hub now hosts a different adapter.
        legacy = "sdivyanshu90/datasuture-ministral-14b"
        pinned = {"revision": "ad15cf607fe7ee1158d47b7294c5ebce449ca4f9"} if args.adapter == legacy else {}
        model = PeftModel.from_pretrained(model, args.adapter, **pinned)
    model.eval()
    set_seed(args.seed)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    rows = list(read_rows(args.prompts))
    if not rows or len(rows) != len({row["id"] for row in rows}):
        raise ValueError("empty prompt set or duplicate prompt ID")
    totals = {"prompt_tokens": 0, "completion_tokens": 0}
    started = monotonic()

    prefix = '{"status":' if args.status_first else "{" if args.object_first else ""

    def responses():
        with torch.inference_mode():
            for offset in range(0, len(rows), args.batch_size):
                batch = rows[offset:offset+args.batch_size]
                messages = [row["messages"] for row in batch]
                if args.compact_json:
                    instruction = ("Return one bare JSON object. For repair include only status and sql. "
                                   "For no_change include only status. For needs_clarification include only status "
                                   "and question. Omit explanations and Markdown.")
                    if args.status_first:
                        instruction = instruction.replace("one bare JSON object", "bare JSON with status first")
                    messages = [[{"role": "system", "content": turns[0]["content"] + " " + instruction},
                                 *turns[1:]] for turns in messages]
                rendered = [tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
                           for turns in messages]
                if args.compact_json:
                    rendered = [message + prefix for message in rendered]
                inputs = tokenizer(rendered, add_special_tokens=False, padding=True, return_tensors="pt")
                prompt_counts = inputs.attention_mask.sum(dim=1).tolist()
                width = inputs.input_ids.shape[1]
                generated = model.generate(
                    **inputs.to("cuda"), do_sample=True, temperature=0.2, top_p=0.95, top_k=0,
                    max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                )[:, width:].tolist()
                for row, tokens, prompt_count in zip(batch, generated, prompt_counts, strict=True):
                    end = next((index + 1 for index, token in enumerate(tokens) if token in eos_ids), len(tokens))
                    seq = tokens[:end]
                    totals["prompt_tokens"] += prompt_count
                    totals["completion_tokens"] += end
                    response = tokenizer.decode(seq, skip_special_tokens=True)
                    if args.compact_json:
                        response = prefix + response
                    yield {"id": row["id"], "response": response,
                           "inference": {"prompt_tokens": prompt_count, "completion_tokens": end}}
    write_rows(args.output, responses())
    print(json.dumps({"model": model_id, "revision": revision, "adapter": args.adapter,
                      "seed": args.seed, "tasks": len(rows), "temperature": 0.2, "top_p": 0.95,
                      "max_new_tokens": args.max_new_tokens, "compact_json": args.compact_json, "status_first": args.status_first,
                      "batch_size": args.batch_size, "prompt_sha256": digest(rows),
                      "gpu": torch.cuda.get_device_name(0), "seconds": monotonic()-started, **totals}, indent=2))


def check_match(args):
    reports = [json.loads(path.read_text()) for path in args.reports]
    if any(reports[0][key] != reports[1][key] for key in ("model", "revision")):
        raise ValueError("tokenizer model or revision differs")
    a, b = (report["splits"]["train"] for report in reports)
    for name in ("rows", "rendered_tokens", "completion_tokens"):
        if a[name] != b[name]:
            raise ValueError(f"unmatched {name}: {a[name]} vs {b[name]}")
    if reports[0]["splits"]["validation"] != reports[1]["splits"]["validation"]:
        raise ValueError("validation sets differ")
    print(json.dumps({name: a[name] for name in ("rows", "rendered_tokens", "completion_tokens")}, indent=2))


def main():
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.set_defaults(action=prepare)
    prep.add_argument("train", type=Path)
    prep.add_argument("validation", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--smoke-rows", type=int, choices=range(2, 25))
    prep.add_argument("--tokenizer-dir", type=Path)
    prep.add_argument("--max-length", type=int, default=3072)
    pred = commands.add_parser("predict")
    pred.set_defaults(action=predict)
    pred.add_argument("prompts", type=Path)
    pred.add_argument("output", type=Path)
    pred.add_argument("--seed", type=int, required=True)
    pred.add_argument("--batch-size", type=int, choices=range(1, 17), default=4)
    pred.add_argument("--adapter")
    pred.add_argument("--object-first", action="store_true", help="Reproduce the partial-object decoding trial")
    pred.add_argument("--status-first", action="store_true", help="Reproduce the initial Ministral key-order experiment")
    pred.add_argument("--compact-json", action="store_true")
    pred.add_argument("--max-new-tokens", type=int, default=480)
    for command in (prep, pred):
        command.add_argument("--profile", choices=("qwen", "ministral"), default="qwen")
    checks = commands.add_parser("check-match")
    checks.set_defaults(action=check_match)
    checks.add_argument("reports", type=Path, nargs=2)
    args = cli.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
