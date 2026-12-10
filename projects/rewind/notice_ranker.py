"""Score each source's temporal eligibility; use recorded time to rank accepted sources."""
import argparse
import json
import random
from pathlib import Path

from rewind import SPLITS, dataset


def relation(date, reference):
    return "before" if date < reference else "after" if date > reference else "on"


def question(doc, target, known):
    return (f"Does this notice cover the target day and was it available by the knowledge day? "
            f"Both interval endpoints count. Opening: {relation(doc['start'],target)} target. "
            f"Closing: {relation(doc['end'],target)} target. "
            f"Publication: {relation(doc['recorded'],known)} knowledge day. Answer Y or N.")


def eligible(doc, target, known):
    return doc["start"] <= target <= doc["end"] and doc["recorded"] <= known


def training(out):
    # Draw bounded source histories independently of dev and test. Balance the two answers.
    rng = random.Random(23)
    rows = {"Y": [], "N": []}
    while min(map(len, rows.values())) < 256:
        day, cutoff = (rng.randrange(10,91) for _ in range(2))
        a, b = sorted(day+rng.choice((-4,0,4)) for _ in range(2))
        doc = {"start":a,"end":b,"recorded":cutoff+rng.choice((-3,0,3))}
        answer = "Y" if eligible(doc,day,cutoff) else "N"
        if len(rows[answer]) < 256:
            rows[answer].append({"messages":[{"role":"user","content":question(doc,day,cutoff)},
                                             {"role":"assistant","content":answer}]})
    data=rows["Y"]+rows["N"]
    rng.shuffle(data)
    out.write_text("".join(json.dumps(r)+"\n" for r in data))


def evaluation(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                device_map={"":"cuda:0"},attn_implementation="sdpa",quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16))
    tok=AutoTokenizer.from_pretrained(args.base)
    tok.padding_side="left"
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    ids=[tok.encode(label,add_special_tokens=False) for label in ("N","Y")]
    if any(len(i)!=1 for i in ids):
        raise ValueError("expected a single token per label")
    label_ids=[i[0] for i in ids]
    splits=("test","test_2","test_3") if args.split=="heldout" else (args.split,)
    report={}
    for name in ("base","adapter"):
        if name=="adapter":
            model=PeftModel.from_pretrained(model,args.adapter)
        model.eval()
        cache={}
        for split in splits:
            rows=dataset(split)
            prompts=sorted({question(d,r["target"],r["known"]) for r in rows for d in r["documents"]})
            with torch.inference_mode():
                todo=[p for p in prompts if p not in cache]
                for start in range(0,len(todo),4):
                    batch=todo[start:start+4]
                    turns=[[{"role":"user","content":p}] for p in batch]
                    x=tok.apply_chat_template(turns,tokenize=True,add_generation_prompt=True,
                        padding=True,return_dict=True,return_tensors="pt").to(model.device)
                    logits=model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,label_ids]
                    cache.update(zip(batch,logits.argmax(-1).tolist(),strict=True))
            predictions=[]
            for r in rows:
                docs=r["documents"]
                accepted=[d for d in docs if cache[question(d,r["target"],r["known"])]]
                chosen=max(accepted,key=lambda d:d["recorded"])["label"] if accepted else "N"
                # Control that ranks by knowledge time alone, ignoring the effective interval.
                visible=[d for d in docs if d["recorded"]<=r["known"]]
                latest=max(visible,key=lambda d:d["recorded"])["label"] if visible else "N"
                predictions.append({"group":r["group"],"known":r["known"],"expected":r["answer"],
                                    "predicted":chosen,"knowledge_only":latest})
            hits=[p["predicted"]==p["expected"] for p in predictions]
            result={"correct":sum(hits),"total":len(rows),"paired_correct":
                sum(x and y for x,y in zip(hits[::2],hits[1::2])),"groups":len(rows)//2,
                "distinct_prompts":len(prompts),"predictions":predictions}
            print(name,split,result["correct"],len(rows),flush=True)
            report.setdefault(split,{})[name]=result
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    training_args=sub.add_parser("generate"); training_args.add_argument("output",type=Path)
    test=sub.add_parser("eval"); test.add_argument("--base",required=True);test.add_argument("--adapter",required=True)
    test.add_argument("--output",type=Path,required=True); test.add_argument("--split",choices=["dev","heldout"],required=True)
    opts=parser.parse_args()
    if opts.command=="generate":
        training(opts.output)
    else:
        evaluation(opts)
