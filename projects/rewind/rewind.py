"""Generate synthetic price histories and evaluate evidence selection at two knowledge dates."""
import argparse
import hashlib
import json
import random
from pathlib import Path

SPLITS = {"train": (0, 128), "dev": (2000, 24), "test": (4000, 64), "test_2": (6000, 64), "test_3": (8000, 64)}
CHOICES = "ABCDN"
INSTRUCTION = ("Pick the latest notice recorded by the knowledge day whose effective interval "
               "includes the target day (both endpoints inclusive). Answer A, B, C, D, or N if none qualifies.")


def pair(seed, order, split):
    rng = random.Random(seed)
    day = rng.randint(12, 56)
    cutoff = rng.randint(16, 48)
    # Three different profiles each have an answer-changing pair of questions.
    profile = order % 3
    entries = [
        (day - rng.randint(1, 6), day + rng.randint(0, 5), cutoff, "correction"),
        (day + 1, day + 7, cutoff - 2, "irrelevant"),
        (day - 8, day - 1, cutoff - 3, "expired"),
        (day - 2, day + 2, cutoff - 6, "old"),
    ]
    if profile == 1:
        entries[-1] = (day - 5, day - 1, cutoff - 6, "expired")
    elif profile == 2:
        entries[1] = (day, day + 7, cutoff + 4, "later")
    if split != "train" and order % 2:
        # Boundary generalization: a one-day correction, absent during training.
        entries[0] = (day, day, cutoff, "correction")
    rng.shuffle(entries)
    records = [dict(label=label, start=a, end=b, recorded=t, price=rng.randrange(20, 990))
               for label, (a,b,t,_) in zip(CHOICES, entries)]
    for known in ((cutoff - 1, cutoff) if profile != 2 else (cutoff, cutoff + 4)):
        visible = [r for r in records if r["start"] <= day <= r["end"] and r["recorded"] <= known]
        answer = max(visible, key=lambda r:r["recorded"])["label"] if visible else "N"
        lines = [f"{r['label']}: effective {r['start']}..{r['end']}, recorded {r['recorded']}, price {r['price']}." for r in records]
        prompt = "\n".join([INSTRUCTION, *lines, f"Target day {day}. Knowledge day {known}. Answer:"])
        yield dict(group=seed, target=day, known=known, documents=records, prompt=prompt, answer=answer)


def dataset(split):
    start, count = SPLITS[split]
    return [row for i in range(count) for row in pair(start+i,i,split)]


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        rows = dataset(split)
        with (out / f"{split}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True)+"\n")
        if split == "train":
            with (out / "sft.jsonl").open("w") as f:
                for row in rows:
                    f.write(json.dumps({"messages":[{"role":"user","content":row["prompt"]},
                             {"role":"assistant","content":row["answer"]}]})+"\n")


def evaluate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"":"cuda:0"},
            attn_implementation="sdpa", quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
    tokens = [tok.encode(c,add_special_tokens=False) for c in CHOICES]
    assert all(len(t)==1 for t in tokens)
    label_ids = [t[0] for t in tokens]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    splits = ("test", "test_2", "test_3") if args.split == "heldout" else (args.split,)
    out = {split: {} for split in splits}
    for name in ("base","adapter") if args.adapter else ("base",):
        if name == "adapter":
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        for split in splits:
            rows = dataset(split)
            predictions = []
            with torch.inference_mode():
                for start in range(0,len(rows),args.batch_size):
                    batch = rows[start:start+args.batch_size]
                    chats = [[{"role":"user","content":row["prompt"]}] for row in batch]
                    inputs = tok.apply_chat_template(chats, tokenize=True, add_generation_prompt=True,
                                padding=True, return_tensors="pt", return_dict=True).to(model.device)
                    logits = model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1]
                    indices = logits[:,label_ids].argmax(dim=1).tolist()
                    for row,index in zip(batch,indices,strict=True):
                        predictions.append(dict(group=row["group"],known=row["known"],
                                                expected=row["answer"],predicted=CHOICES[index]))
            hits = [p["expected"] == p["predicted"] for p in predictions]
            out[split][name] = {"correct":sum(hits),"total":len(hits),
                "both_queries_correct":sum(a and b for a,b in zip(hits[::2],hits[1::2])),
                "groups":len(hits)//2,"predictions":predictions}
            print(split, name, sum(hits), len(hits), flush=True)
            out[split]["data_sha256"]=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    Path(args.output).write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate"); g.add_argument("out",type=Path)
    e=sub.add_parser("eval"); e.add_argument("--base",required=True); e.add_argument("--adapter")
    e.add_argument("--split",choices=["dev","test","test_2","test_3","heldout"],required=True); e.add_argument("--output",required=True)
    e.add_argument("--batch-size",type=int,default=4)
    a=p.parse_args()
    if a.command == "generate":
        generate(a.out)
    else:
        evaluate(a)
