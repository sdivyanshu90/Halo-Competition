"""Use the native Halo SFT trainer and score disjoint paired cases with its own collator."""
import argparse
import base64
import contextlib
import io
import json
import math
import os
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from datasets import Dataset,DatasetDict,Image,Sequence
from huggingface_hub import snapshot_download
from tasks import CHOICES, SEEDS, split

FAMILIES={
  "gpt":("openai/gpt-oss-20b","6cee5e81ee83917806bbde320786a8fb61efebee","gptoss/gptoss-20b-multinode-ep.yaml"),
  "inkling":("thinkingmachines/Inkling-2-Mini","fcd43a4241eb71e9f56f5f4d4bb125438cc613d9","inkling2/inkling2-mini-1gpu-lora.yaml"),
  "muse":("meta-models/Muse-Glimmer-30B","1297fd7dfeac4598948a5d15886968435c81c2b7","muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml")
}


def persist(rows,path):
    with path.open("w") as f:
        for row in rows:
            pics=[]
            for pic in row["images"]:
                b=io.BytesIO();pic.save(b,format="PNG")
                pics.append(base64.b64encode(b.getvalue()).decode())
            print(json.dumps({**row,"images":pics}),file=f)


def as_dataset(rows, placeholder=None):
    data=[{"messages":[{"role":"user","content":r["prompt"]},{"role":"assistant","content":placeholder or r["answer"]}]} for r in rows]
    if rows[0]["images"]:
        for obj,row in zip(data,rows):
            obj["images"]=row["images"]
        return Dataset.from_list(data).cast_column("images",Sequence(Image()))
    return Dataset.from_list(data)


def scored(trainer, family, gold, base_arm):
    processor=trainer.processing_class
    tokenizer=getattr(processor,"tokenizer",processor)
    ds=trainer.eval_dataset
    if not hasattr(ds,"__len__") or len(ds)!=len(gold):
        raise ValueError(f"expected {len(gold)} held-out rows, got {len(ds) if ds is not None else None}")
    model=trainer.model
    model.eval()
    letter_ids={}
    for prefix in (""," ","\n"):
        ids=[tokenizer.encode(prefix+letter,add_special_tokens=False)[-1] for letter in CHOICES[family]]
        if len(set(ids))==len(ids):
            for ix,id_ in enumerate(ids):
                letter_ids.setdefault(id_,(CHOICES[family][ix],ids))
    outputs=[]
    # Logits preceding the answer are causally independent of the answer and later tokens.
    cm=model.disable_adapter() if base_arm else contextlib.nullcontext()
    with cm,torch.inference_mode():
        for i in range(len(ds)):
            x=trainer._prepare_inputs(trainer.data_collator([ds[i]]))
            ids=x["input_ids"][0].tolist()
            full=tokenizer.decode(ids,skip_special_tokens=False)
            ident=re.search(r"Case ([a-f0-9]{12})",full).group(1)
            if ident not in gold:raise ValueError("unexpected evaluation ID")
            labels=x.pop("labels")[0].tolist()
            pos=next(j for j in range(len(ids)-1,0,-1) if labels[j]!=-100 and ids[j] in letter_ids)
            letter,allowed=letter_ids[ids[pos]]
            assert letter==CHOICES[family][0], (letter,full[-120:])
            if family=="muse" and not any("pixel" in k for k in x):raise ValueError("missing visual input")
            for key in ("num_items_in_batch","loss_weights"):
                x.pop(key,None)
            logits=model(**x,use_cache=False).logits[0,pos-1,allowed]
            if not torch.isfinite(logits).all():raise ValueError("nonfinite label scores")
            outputs.append({"id":ident,"seed":gold[ident]["seed"],"group":gold[ident]["group"],
                            "expected":gold[ident]["answer"],"predicted":CHOICES[family][int(logits.argmax())]})
    if len({r['id'] for r in outputs})!=len(gold):raise ValueError("repeated evaluation case")
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=FAMILIES); parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=72);parser.add_argument("--worlds",type=int,default=16)
    parser.add_argument("--adapter",help="Evaluate a saved adapter instead of training")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--vision-control",choices=["normal","swapped","blank"],default="normal")
    args=parser.parse_args();family=args.family
    out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    local=Path(tempfile.mkdtemp()); ws=Path(os.environ.get("HALO_CHECKOUT",Path.cwd() if (Path.cwd()/"scripts/training/sft.py").is_file() else "/workspace"))
    os.chdir(ws);sys.path.insert(0,str(ws))
    model,rev,recipe=FAMILIES[family]
    train=split(family,73,96);seeds=SEEDS if family=="inkling" else [10711,20717,30727]
    test=[r for seed in seeds for r in split(family,seed,args.worlds)]
    if args.vision_control!="normal":
        if family!="muse" or not args.adapter:raise ValueError("image controls require a trained Muse adapter")
        from PIL import Image as PillowImage
        for case in test:
            if args.vision_control=="swapped":case["images"]=case["images"][::-1]
            else:case["images"]=[PillowImage.new("RGB",img.size,"white") for img in case["images"]]
    gold={r['id']:r for r in test}
    assert len(gold)==len(test) and not gold.keys() & {r['id'] for r in train}
    persist(train,out/"train.jsonl");persist(test,out/"test.jsonl")
    DatasetDict({"train":as_dataset(train),"test":as_dataset(test,CHOICES[family][0])}).save_to_disk(str(local/"data"))
    model_path=snapshot_download(model,revision=rev,ignore_patterns=["original/*","*.bin","*.gguf","*.onnx"])
    cfg=yaml.safe_load((ws/"examples/sft"/recipe).read_text())
    cfg.update(model_name_or_path=model_path,dataset=[str(local/"data")],test_size=None,eval_strategy="no",report_to="none",
        save_only_model=True,save_strategy="steps",save_steps=args.steps,max_steps=args.steps,
        packing=False,per_device_train_batch_size=1 if family=="muse" else 2,
        gradient_accumulation_steps=1,max_length=2048 if family=="muse" else 512,
        gradient_checkpointing=False,seed=73,dataset_num_proc=1,dataloader_num_workers=0,
        output_dir=str(out/"adapter"),logging_steps=8,lora_r=8,lora_alpha=16,
        learning_rate=0.00025,warmup_steps=4,use_liger_kernel=False)
    if family=="gpt":
        cfg.update(expert_parallel_size=1,use_peft=True,lora_target_modules=["q_proj","v_proj"],attn_implementation="eager")
    if family=="muse":
        cfg["images_field"]="images"
        cfg["lora_target_modules"]=r".*(language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj|o_proj)|vision_tower\.layers\.\d+\.attn\.(q_proj|v_proj|proj))"
        cfg["lora_r"]=16
        cfg["lora_alpha"]=32
    config=local/"recipe.yaml";config.write_text(yaml.safe_dump(cfg));(out/"recipe.yaml").write_text(config.read_text())
    from halo.trainers.sft import DistributedSFTTrainer
    original=DistributedSFTTrainer.train
    def measure_and_train(self,*a,**kw):
        base=scored(self,family,gold,True)
        (out/"base.json").write_text(json.dumps(base))
        if args.adapter:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            adapter=Path(args.adapter)
            if not adapter.is_dir():adapter=Path(snapshot_download(args.adapter,revision=args.adapter_revision,allow_patterns=['adapter_model.safetensors','adapter_config.json']))
            set_peft_model_state_dict(self.model,load_file(str(adapter/'adapter_model.safetensors')))
            result=None
        else:
            self.model.train()
            result=original(self,*a,**kw)
        chosen=scored(self,family,gold,False)
        record={"base":base,"adapter":chosen,"model":model,"revision":rev,"steps":args.steps,
          "gpu":subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],text=True).strip()}
        (out/"result.json").write_text(json.dumps(record,indent=2))
        print("SCORES",sum(r['expected']==r['predicted'] for r in base),sum(r['expected']==r['predicted'] for r in chosen),len(chosen),flush=True)
        if args.adapter:raise SystemExit(0)
        return result
    DistributedSFTTrainer.train=measure_and_train
    script=ws/"scripts/training/sft.py";sys.argv=[str(script),str(config)]
    runpy.run_path(str(script),run_name="__main__")

if __name__=="__main__":
    main()
