"""Generate both passes of the exception coverage test with frozen weights."""

import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .coverage_probe import PIN, WEIGHTS, prompts
from .dispatch import MODEL, REVISION, generate, write


def run(out, reserved=False):
    batch = prompts(reserved=reserved)
    if len({p["messages"][1]["content"] for p in batch}) != len(batch):
        raise ValueError("duplicate prompts")
    base = snapshot_download(
        MODEL,
        revision=REVISION,
        token=False,
        max_workers=2,
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"],
    )
    checkpoint = snapshot_download(WEIGHTS, revision=PIN, allow_patterns=["adapter*"], token=False)
    tok = AutoTokenizer.from_pretrained(base, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    out.mkdir(parents=True, exist_ok=True)
    for arm in ("base", "adapter"):
        if arm == "adapter":
            model = PeftModel.from_pretrained(model, checkpoint)
        model.eval()
        write(out / f"{arm}.jsonl", generate(model, tok, batch))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reserved", action="store_true")
    args = cli.parse_args()
    run(args.out, args.reserved)
