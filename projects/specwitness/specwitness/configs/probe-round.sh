#!/usr/bin/env bash
# Train one compact assertion adapter and evaluate both scheduled checkpoints.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! -d "$1" || ( $# -eq 3 && "$3" != features ) ]]; then
    echo "Usage: bash probe-round.sh INPUTS NEW_OUTPUT_DIRECTORY [features]" >&2
    exit 2
fi
inputs=$(realpath "$1")
out=$(realpath -m "$2")
sources=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
export PYTHONPATH="$sources${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-/tmp/specwitness-hf-cache}"
export PYTHONUNBUFFERED=1
mkdir "$out"

python - "$sources/specwitness/configs/qwen3-4b-sft.yaml" "$inputs" "$out" "${3:-plain}" <<'PY'
import json
import sys
from pathlib import Path

import yaml

template, inputs, out = map(Path, sys.argv[1:4])
features = sys.argv[4] == "features"
rows = json.loads((inputs / "preflight.json").read_text())["splits"]["train"]["rows"]
if rows != (864 if features else 432):
    raise SystemExit("Probe round does not match the preflight-approved fit rows")
settings = yaml.safe_load(template.read_text())
settings.update(dataset=str(inputs / "dataset"), output_dir=str(out / "checkpoints"),
                push_to_hub=False, num_train_epochs=1.0 if features else 2.0, max_steps=216, save_steps=108,
                gradient_accumulation_steps=4, learning_rate=0.00005, warmup_steps=8)
(out / "resolved-config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
PY

halo launch sft "$out/resolved-config.yaml" --nproc 1 2>&1 | tee "$out/train.log"
for step in 108 216; do
    test -f "$out/checkpoints/checkpoint-$step/adapter_config.json"
done
echo "Probe training completed, both checkpoints saved"

for seed in 73 193 911; do
    for arm in base p108 p216; do
        adapter=()
        if [[ "$arm" != base ]]; then
            adapter=(--adapter "$out/checkpoints/checkpoint-${arm#p}")
        fi
        echo "Starting $arm evaluation, seed $seed"
        python -m specwitness.halo predict "$inputs/prompts.jsonl" "$out/$arm-$seed.jsonl" \
            --seed "$seed" --batch-size 12 --max-new-tokens 128 --progress "${adapter[@]}" \
            > "$out/$arm-$seed-usage.json"
        echo "Finished $arm evaluation, seed $seed"
    done
done
