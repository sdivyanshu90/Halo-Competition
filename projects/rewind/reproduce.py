"""Reproduce the Rewind Nemotron entry from the root of the public Halo checkout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from huggingface_hub import snapshot_download
import yaml
from notice_ranker import training

BASE = "nvidia/OpenReasoning-Nemotron-1.5B"
BASE_REV = "f7e9c457f57387ce4eefa856795a5afa0622ec56"
ADAPTER = "sdivyanshu90/rewind-openreasoning-nemotron-1.5b"
HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["eval","train"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--adapter",default=ADAPTER)
    p.add_argument("--adapter-revision")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    base = snapshot_download(BASE,revision=BASE_REV,allow_patterns=["*.safetensors","*.json","*.txt","*.jinja"])
    if args.command=="train":
        data = args.out.resolve()/"notices.jsonl"
        training(data)
        recipe=yaml.safe_load((HERE/"ranker.yaml").read_text())
        recipe.update(model_name_or_path=base,dataset=[str(data)],output_dir=str(args.out.resolve()/"adapter"))
        config=args.out/"resolved.yaml"
        config.write_text(yaml.safe_dump(recipe,sort_keys=False))
        trainer=Path.cwd()/"scripts/training/sft.py"
        if not trainer.is_file():
            trainer=Path("/workspace/scripts/training/sft.py")
        subprocess.run([sys.executable,str(trainer),str(config)],check=True)
    else:
        adapter=Path(args.adapter)
        if not adapter.is_dir():
            adapter=Path(snapshot_download(args.adapter,revision=args.adapter_revision,
                         allow_patterns=["adapter_model.safetensors","adapter_config.json"]))
        start=time.monotonic()
        dest=args.out/"heldout.json"
        subprocess.run([sys.executable,str(HERE/"notice_ranker.py"),"eval","--base",base,
                        "--adapter",str(adapter),"--split","heldout","--output",str(dest)],check=True)
        report=json.loads(dest.read_text())
        for key,value in report.items():
            print(key,{arm:value[arm]["correct"] for arm in ("base","adapter")})
        print(f"Evaluation took {time.monotonic()-start:.1f}s")

if __name__=="__main__":
    main()
