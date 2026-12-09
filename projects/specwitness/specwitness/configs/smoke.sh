#!/usr/bin/env bash
# Run inside the Halo 1.3.0 training image. Inputs stay on a read-only mount.
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: bash smoke.sh DATASET_DIRECTORY PROMPTS_JSONL NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi

dataset=$(realpath "$1")
prompts=$(realpath "$2")
out=$(realpath -m "$3")
sources=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
config="$sources/specwitness/configs/qwen3-4b-sft.yaml"
if [[ ! -f "$dataset/dataset_dict.json" || ! -s "$prompts" ]]; then
    echo "A saved dataset with explicit splits and a prompt file are required." >&2
    exit 2
fi

mkdir "$out"
export PYTHONPATH="$sources${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-/tmp/specwitness-hf-cache}"

python - "$config" "$dataset" "$out" <<'PY'
import sys
from pathlib import Path

import yaml

template, dataset, output = sys.argv[1:]
out = Path(output)
settings = yaml.safe_load(Path(template).read_text())
settings.update(dataset=dataset, output_dir=str(out / "checkpoint"), push_to_hub=False,
                max_steps=20, save_steps=20)
(out / "resolved-config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
PY

python -m specwitness.halo predict "$prompts" "$out/base.jsonl" --seed 73 > "$out/base-usage.json"
halo launch sft "$out/resolved-config.yaml" --nproc 1 2>&1 | tee "$out/train.log"

adapter="$out/checkpoint"
if [[ ! -f "$adapter/adapter_config.json" && -f "$adapter/checkpoint-20/adapter_config.json" ]]; then
    adapter="$adapter/checkpoint-20"
fi
if [[ ! -f "$adapter/adapter_config.json" ]]; then
    echo "Halo finished without an adapter configuration." >&2
    exit 1
fi
python -m specwitness.halo predict "$prompts" "$out/adapter.jsonl" \
    --seed 73 --adapter "$adapter" > "$out/adapter-usage.json"
