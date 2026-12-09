"""Evaluate a local frozen Gemma model or its LoRA adapter on the saved recovery split."""

import argparse
import json
from collections import Counter
from pathlib import Path


def evaluate(base, adapter, split, dest, seeds, batch_size):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    rows = [json.loads(line) for line in split.read_text().splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    with dest.open("x") as stream, torch.inference_mode():
        for seed in seeds:
            set_seed(seed)
            counts = Counter()
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                texts = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for row in batch
                ]
                inputs = tokenizer(
                    texts, padding=True, add_special_tokens=False, return_tensors="pt"
                ).to(model.device)
                tokens = model.generate(
                    **inputs,
                    do_sample=True,
                    top_p=0.95,
                    temperature=0.2,
                    max_new_tokens=32,
                    pad_token_id=tokenizer.pad_token_id,
                )
                completions = tokenizer.batch_decode(
                    tokens[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )
                for row, text in zip(batch, completions, strict=True):
                    try:
                        parsed = json.loads(text)
                    except ValueError:
                        parsed = None
                    correct = parsed == {"action": row["action"]}
                    counts["exact"] += correct
                    print(
                        json.dumps(
                            {
                                "id": row["id"],
                                "group": row["group"],
                                "seed": seed,
                                "raw": text,
                                "target": row["action"],
                                "exact": correct,
                            }
                        ),
                        file=stream,
                        flush=True,
                    )
            print(f"seed {seed}: {counts['exact']}/{len(rows)}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base")
    cli.add_argument("split", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--adapter")
    cli.add_argument("--seeds", nargs="+", type=int, default=[73, 193, 911])
    cli.add_argument("--batch-size", type=int, default=2)
    args = cli.parse_args()
    evaluate(
        args.base, args.adapter, args.split, args.output, args.seeds, args.batch_size
    )
