"""Use Halo to learn and freely generate a compact program for a single invoice clause."""

import argparse
import json
import logging
import os
import runpy
import sys
import tempfile
from pathlib import Path

import retention
import torch
import yaml
from amendments import PARSER_TASK, cases, training
from datasets import Dataset, DatasetDict
from huggingface_hub import snapshot_download
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import set_seed

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
TEMPLATE = "<|start|>assistant<|channel|>final<|message|>"


def save(dest, records):
    with dest.open("w") as out:
        for item in records:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")


def generate(model, processor, batch, path):
    set_seed(73)
    tok = getattr(processor, "tokenizer", processor)
    padding = tok.padding_side
    stop = tok.convert_tokens_to_ids("<|return|>")
    if tok.convert_ids_to_tokens(stop) != "<|return|>":
        raise ValueError("missing Harmony stop token")
    model.eval()
    predicted = []
    device = next(model.parameters()).device
    router_logits = model.config.output_router_logits
    try:
        # Auxiliary training loss compares all prompt tokens. Cached decoding only returns the newest token.
        model.config.output_router_logits = False
        tok.padding_side = "left"
        with torch.inference_mode():
            for offset in range(0, len(batch), 16):
                chunk = batch[offset : offset + 16]
                texts = [
                    tok.apply_chat_template(q["messages"], tokenize=False, add_generation_prompt=True) for q in chunk
                ]
                if any(not t.endswith(TEMPLATE) for t in texts):
                    raise ValueError("generation must start at the final assistant boundary")
                enc = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
                length = enc.input_ids.shape[1]
                if length + 64 > 1024:
                    raise ValueError("overlong invoice input")
                output = model.generate(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                    do_sample=False,
                    max_new_tokens=64,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=stop,
                )[:, length:].tolist()
                for rec, seq, n in zip(chunk, output, enc.attention_mask.sum(1).tolist(), strict=True):
                    end = seq.index(stop) if stop in seq else len(seq)
                    predicted.append(
                        {
                            "id": rec["id"],
                            "raw": tok.decode(seq[:end], skip_special_tokens=False),
                            "stopped": end < len(seq),
                            "input_tokens": n,
                            "generated_tokens": end + int(end < len(seq)),
                        }
                    )
    finally:
        tok.padding_side = padding
        model.config.output_router_logits = router_logits
    save(path, predicted)


def load(model, adapter, revision):
    if not Path(adapter).is_dir():
        if not revision:
            raise ValueError("pin the published checkpoint")
        adapter = snapshot_download(adapter, revision=revision, token=False, allow_patterns=["adapter*"])
    state = load_file(str(Path(adapter) / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, state)
    saved = get_peft_model_state_dict(model)
    if set(state) != set(saved) or any(
        not torch.equal(saved[k].cpu(), v.to(saved[k].dtype)) for k, v in state.items()
    ):
        raise ValueError("mismatched adapter tensors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=["dev", "audit", "review", "language", "memos"], default="dev")
    cli.add_argument("--groups", type=int, default=8)
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    cli.add_argument("--samples", type=int, default=2304)
    cli.add_argument("--steps", type=int, default=1152)
    cli.add_argument("--rate", type=float, default=0.00005)
    cli.add_argument("--adapter")
    cli.add_argument("--revision")
    cli.add_argument("--retention", action="store_true")
    cli.add_argument("--demos", action="store_true")
    cli.add_argument("--pairs", type=Path, help="Optional local JSONL with old and new clauses for comparison")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if not args.adapter and (args.split != "dev" or args.demos or args.fresh_seeds):
        cli.error("held-out conditions need frozen weights")
    if min(args.groups, args.samples, args.steps) <= 0 or not (0 < args.rate < 1):
        cli.error("invalid schedule")
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    train = training(args.samples)
    if args.pairs is None:
        test = cases(args.split, args.groups, args.fresh_seeds)
    else:
        if not args.adapter or args.fresh_seeds or args.split != "dev":
            cli.error("custom pairs require a frozen checkpoint and replace the built-in split")
        from amend_compare import documents  # noqa: PLC0415

        test = documents(args.pairs)
    examples = [m for t in train[:2] for m in t["messages"]] if args.demos else []
    batch = [
        {"id": r["id"], "messages": [*examples, {"role": "user", "content": PARSER_TASK + r["text"]}]} for r in test
    ]
    texts = {row["messages"][0]["content"] for row in train}
    if len({q["messages"][-1]["content"] for q in batch} - texts) != len(test):
        raise ValueError("duplicate or overlapping prompt")
    save(dest / "train.jsonl", train)
    save(dest / "inputs.jsonl", batch)
    save(dest / "cases.jsonl", test)
    folder = Path(tempfile.mkdtemp())
    root = Path(os.environ.get("HALO_CHECKOUT", Path.cwd())).resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    DatasetDict({"train": Dataset.from_list(train)}).save_to_disk(str(folder / "examples"))
    model_path = snapshot_download(
        MODEL,
        revision=REVISION,
        token=False,
        max_workers=2,
        ignore_patterns=["original/*", "*.bin", "*.gguf", "*.onnx"],
    )
    cfg = yaml.safe_load(Path("examples/sft/gptoss/gptoss-20b-multinode-ep.yaml").read_text())
    cfg.update(
        model_name_or_path=model_path,
        dataset=[str(folder / "examples")],
        test_size=None,
        eval_strategy="no",
        report_to="none",
        save_only_model=True,
        save_strategy="steps",
        save_steps=args.steps,
        max_steps=args.steps,
        packing=False,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        max_length=512,
        gradient_checkpointing=False,
        seed=73,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        output_dir=str(dest / "adapter"),
        logging_steps=20,
        lora_r=32,
        lora_alpha=64,
        learning_rate=args.rate,
        warmup_steps=40,
        use_liger_kernel=False,
        expert_parallel_size=1,
        use_peft=True,
        reset_sinks=False,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        attn_implementation="eager",
        train_on_completions_only=True,
    )
    config = dest / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks  # noqa: PLC0415
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    original = DistributedSFTTrainer.train

    def run(self, *a, **kw):
        if not has_live_attention_sinks(self.model):
            raise ValueError("need pretrained attention sinks")
        with self.model.disable_adapter():
            generate(self.model, self.processing_class, batch, dest / "base.jsonl")
        if args.adapter:
            load(self.model, args.adapter, args.revision)
            result = None
        else:
            self.model.train()
            result = original(self, *a, **kw)
        if not has_live_attention_sinks(self.model):
            raise ValueError("attention sinks disabled")
        generate(self.model, self.processing_class, batch, dest / "adapter.jsonl")
        if args.retention:
            retention.run(self.model, self.processing_class, dest / "retention.json")
        if args.adapter:
            raise SystemExit(0)
        return result

    DistributedSFTTrainer.train = run
    script = root / "scripts/training/sft.py"
    sys.argv = [str(script), str(config)]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
