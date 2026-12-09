"""Sample four actions per synthetic recovery prompt from the frozen EffectLedger SFT policy."""

import argparse
import json
from pathlib import Path

from .compact_recovery import contracts


def sample(base, adapter, output):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    tokenizer = AutoTokenizer.from_pretrained(base)
    base_model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base_model, adapter).to("cuda").eval()
    set_seed(8089)
    with torch.inference_mode(), output.open("x") as stream:
        for case in contracts(28657, 4, "rl-train"):
            messages = [{"role": "user", "content": case["prompt"]}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
                model.device
            )
            ids = model.generate(
                **inputs,
                max_new_tokens=24,
                do_sample=True,
                temperature=1.25,
                top_p=0.99,
                num_return_sequences=4,
                pad_token_id=tokenizer.pad_token_id,
            )
            replies = tokenizer.batch_decode(
                ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
            row = {
                "id": case["id"],
                "prompt": messages,
                "completions": [[{"role": "assistant", "content": r}] for r in replies],
            }
            print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base")
    cli.add_argument("adapter")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    sample(args.base, args.adapter, args.output)
