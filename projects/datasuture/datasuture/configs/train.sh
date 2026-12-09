#!/usr/bin/env bash
# Run within the Halo 1.3.0 image with one supported GPU.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: bash datasuture/configs/train.sh PREPARED_DATASET NEW_OUTPUT UPDATES" >&2
    exit 2
fi
profile=${DATASUTURE_PROFILE:-qwen}
case "$profile" in qwen|ministral) ;; *) exit 2 ;; esac
nproc=${DATASUTURE_GPUS:-1}
[[ "$nproc" =~ ^[1-8]$ ]]
config=$(realpath "$(dirname "${BASH_SOURCE[0]}")/$profile-sft.yaml")
dataset=$(realpath "$1")
out=$(realpath -m "$2")
steps="$3"
test -f "$dataset/dataset_dict.json"
[[ "$steps" =~ ^[1-9][0-9]*$ ]]
mkdir "$out"
python - "$config" "$dataset" "$out" "$steps" <<'PY'
import sys
from pathlib import Path
import yaml

template, dataset, destination, steps = sys.argv[1:]
destination = Path(destination)
config = yaml.safe_load(Path(template).read_text())
config.update(dataset=dataset, output_dir=str(destination / "checkpoint"),
              max_steps=int(steps), save_steps=int(steps), push_to_hub=False)
(destination / "resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
halo launch sft "$out/resolved.yaml" --nproc "$nproc" 2>&1 | tee "$out/train.log"
adapter="$out/checkpoint/checkpoint-$steps"
if [[ -f "$out/checkpoint/adapter_config.json" ]]; then
    adapter="$out/checkpoint"
fi
test -s "$adapter/adapter_config.json"
printf '%s\n' "$adapter" > "$out/adapter-path.txt"
