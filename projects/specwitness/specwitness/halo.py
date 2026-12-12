"""Prepare split-preserving Halo inputs and run pinned Qwen inference in its image."""

import argparse
import json
import sys
import time
from pathlib import Path

from .dataset import read_jsonl, write_jsonl
from .generation import digest

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def token_counts(tokenizer, rows, limit):
    total = supervised = longest = 0
    for row in rows:
        messages = row["messages"]
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        full = tokenizer.apply_chat_template(messages, tokenize=False)
        context = tokenizer(prefix, add_special_tokens=False).input_ids
        tokens = tokenizer(full, add_special_tokens=False).input_ids
        if not prefix.endswith("<|im_start|>assistant\n") or tokens[:len(context)] != context:
            raise ValueError("Qwen assistant prefix differs from the completed message")
        if not len(context) < len(tokens) <= limit:
            raise ValueError("demonstration has empty completion or exceeds the configured token limit")
        total += len(tokens)
        supervised += len(tokens) - len(context)
        longest = max(longest, len(tokens))
    return {"rows": len(rows), "rendered_tokens": total,
            "completion_tokens": supervised, "longest_row": longest}


def prepare(args):
    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    if args.out.exists():
        raise ValueError("output path already exists")
    train, validation = read_jsonl(args.train), read_jsonl(args.validation)
    if args.smoke_rows:
        train = train[:args.smoke_rows]
    if not train or not validation:
        raise ValueError("train and validation must both contain rows")
    if {digest(row) for row in train} & {digest(row) for row in validation}:
        raise ValueError("train and validation contain the same demonstrations")
    tokenizer = (AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
                 if args.tokenizer_dir else AutoTokenizer.from_pretrained(MODEL, revision=REVISION))
    splits = {"train": train, "validation": validation}
    metadata = {name: {"digest": digest(rows), **token_counts(tokenizer, rows, args.max_length)}
                for name, rows in splits.items()}
    DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()}).save_to_disk(str(args.out))
    print(json.dumps({"model": MODEL, "revision": REVISION if not args.tokenizer_dir else None,
                      "tokenizer_directory": str(args.tokenizer_dir) if args.tokenizer_dir else None,
                      "splits": metadata}, indent=2))


def completion_tokens(tokens, stop_ids):
    for index, token in enumerate(tokens):
        if token in stop_ids:
            return tokens[:index + 1]
    return tokens


def predict(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if args.out.exists():
        raise ValueError("output path already exists")
    if not torch.cuda.is_available():
        raise ValueError("CUDA device unavailable")
    rows = read_jsonl(args.prompts)
    if not rows:
        raise ValueError("prompt file is empty")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt IDs")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    if args.adapter:
        from peft import PeftModel

        # This command evaluates the earlier probe study. The Hub now hosts a different adapter.
        legacy = "sdivyanshu90/specwitness-halo"
        pinned = {"revision": "88b228883b3871100fb36e23dc8ea7c5316b7cfb"} if args.adapter == legacy else {}
        model = PeftModel.from_pretrained(model, args.adapter, **pinned)
    model.eval()
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else (eos,))
    usage = {"prompt_tokens": 0, "generated_tokens": 0}
    started = time.monotonic()
    with torch.inference_mode():
        def predictions():
            for offset in range(0, len(rows), args.batch_size):
                batch = rows[offset:offset + args.batch_size]
                rendered = [tokenizer.apply_chat_template(
                    row["messages"], tokenize=False, add_generation_prompt=True
                ) for row in batch]
                inputs = tokenizer(
                    rendered, padding=True, return_tensors="pt", add_special_tokens=False
                )
                usage["prompt_tokens"] += int(inputs.attention_mask.sum())
                length = inputs.input_ids.shape[1]
                result = model.generate(
                    **inputs.to("cuda"), max_new_tokens=args.max_new_tokens, do_sample=True,
                    temperature=args.temperature, top_p=0.95, top_k=0,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row, sequence in zip(batch, result[:, length:].tolist(), strict=True):
                    answer = completion_tokens(sequence, stop_ids)
                    usage["generated_tokens"] += len(answer)
                    yield {"id": row["id"], "response": tokenizer.decode(answer, skip_special_tokens=True)}
                if args.progress:
                    print(f"{offset + len(batch)}/{len(rows)} responses, "
                          f"{usage['generated_tokens']} generated tokens", file=sys.stderr, flush=True)

        write_jsonl(args.out, predictions())
    print(json.dumps({"model": MODEL, "revision": REVISION, "adapter": args.adapter,
                      "seed": args.seed, "temperature": args.temperature,
                      "batch_size": args.batch_size,
                      "max_new_tokens": args.max_new_tokens, "tasks": len(rows),
                      "prompt_digest": digest(rows), "seconds": time.monotonic() - started,
                      **usage}, indent=2))


def main():
    cli = argparse.ArgumentParser(prog="python -m specwitness.halo")
    commands = cli.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.set_defaults(run=prepare)
    prep.add_argument("train", type=Path)
    prep.add_argument("validation", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--smoke-rows", choices=range(2, 17), type=int)
    prep.add_argument("--max-length", type=int, default=2048)
    prep.add_argument("--tokenizer-dir", type=Path)
    pred = commands.add_parser("predict")
    pred.set_defaults(run=predict)
    pred.add_argument("prompts", type=Path)
    pred.add_argument("out", type=Path)
    pred.add_argument("--adapter")
    pred.add_argument("--seed", type=int, required=True)
    pred.add_argument("--max-new-tokens", type=int, default=384)
    pred.add_argument("--temperature", type=float, default=0.2)
    pred.add_argument("--batch-size", choices=range(1, 33), type=int, default=1)
    pred.add_argument("--progress", action="store_true")
    args = cli.parse_args()
    try:
        args.run(args)
    except (ImportError, OSError, ValueError) as error:
        cli.exit(2, f"{cli.prog}: {error}\n")


if __name__ == "__main__":
    main()
