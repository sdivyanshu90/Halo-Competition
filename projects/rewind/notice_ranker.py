"""Score each source's temporal eligibility; use recorded time to rank accepted sources."""

import argparse
import json
import logging
from pathlib import Path

from histories import dataset, eligible, question, training


def evaluation(args):
    import torch  # noqa: PLC0415 - leave generation independent of CUDA
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: PLC0415

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        ),
    )
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = [tok.encode(label, add_special_tokens=False) for label in ("N", "Y")]
    if any(len(i) != 1 for i in ids):
        raise ValueError("expected a single token per label")
    label_ids = [i[0] for i in ids]
    splits = ("test", "test_2", "test_3") if args.split == "heldout" else (args.split,)
    report = {}
    for name in ("base", "adapter"):
        if name == "adapter":
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        cache = {}
        for split in splits:
            rows = dataset(split)
            prompts = sorted({question(d, r["target"], r["known"]) for r in rows for d in r["documents"]})
            with torch.inference_mode():
                todo = [p for p in prompts if p not in cache]
                for start in range(0, len(todo), 32):
                    batch = todo[start : start + 32]
                    turns = [[{"role": "user", "content": p}] for p in batch]
                    x = tok.apply_chat_template(
                        turns,
                        tokenize=True,
                        add_generation_prompt=True,
                        padding=True,
                        return_dict=True,
                        return_tensors="pt",
                    ).to(model.device)
                    logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, label_ids]
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite answer logits")
                    cache.update(zip(batch, logits.argmax(-1).tolist(), strict=True))
            if len(prompts) != sum(len(r["documents"]) for r in rows):
                raise ValueError("Repeated document question")
            predictions = []
            for r in rows:
                docs = r["documents"]
                accepted = [d for d in docs if cache[question(d, r["target"], r["known"])]]
                chosen = max(accepted, key=lambda d: d["recorded"])["label"] if accepted else "N"
                # Control that ranks by knowledge time alone, ignoring the effective interval.
                visible = [d for d in docs if d["recorded"] <= r["known"]]
                latest = max(visible, key=lambda d: d["recorded"])["label"] if visible else "N"
                active = [d for d in docs if d["start"] <= r["target"] <= d["end"]]
                interval_only = max(active, key=lambda d: d["recorded"])["label"] if active else "N"
                predictions.append(
                    {
                        "profile": r["profile"],
                        "interval_only": interval_only,
                        "admitted": [d["label"] for d in accepted],
                        "eligible": [d["label"] for d in docs if eligible(d, r["target"], r["known"])],
                        "group": r["group"],
                        "known": r["known"],
                        "expected": r["answer"],
                        "predicted": chosen,
                        "knowledge_only": latest,
                    }
                )
            hits = [p["predicted"] == p["expected"] for p in predictions]
            result = {
                "correct": sum(hits),
                "total": len(rows),
                "paired_correct": sum(x and y for x, y in zip(hits[::2], hits[1::2], strict=True)),
                "groups": len(rows) // 2,
                "document_correct": sum(
                    len(r["documents"]) - len(set(p["admitted"]) ^ set(p["eligible"]))
                    for r, p in zip(rows, predictions, strict=True)
                ),
                "distinct_prompts": len(prompts),
                "predictions": predictions,
            }
            logging.info("%s %s %s/%s", name, split, result["correct"], len(rows))
            report.setdefault(split, {})[name] = result
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training_args = sub.add_parser("generate")
    training_args.add_argument("output", type=Path)
    test = sub.add_parser("eval")
    test.add_argument("--base", required=True)
    test.add_argument("--adapter", required=True)
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--split", choices=["dev", "heldout"], required=True)
    opts = parser.parse_args()
    if opts.command == "generate":
        training(opts.output)
    else:
        evaluation(opts)
