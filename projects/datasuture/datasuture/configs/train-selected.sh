#!/usr/bin/env bash
# Train the selected adapter from the public, pinned curriculum in the Halo image.
set -euo pipefail
out=$(realpath -m "${1:?provide a new scratch directory}")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir "$out"
data=$(python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("sdivyanshu90/datasuture-mistral-data", repo_type="dataset",
                       revision="87d5da958eeb115579c7362333336d74ea396037",
                       allow_patterns=["train.jsonl", "validation.jsonl"]))
PY
)
python -m datasuture.training prepare "$data/train.jsonl" "$data/validation.jsonl" "$out/dataset" --profile ministral
DATASUTURE_PROFILE=ministral DATASUTURE_GPUS=1 bash datasuture/configs/train.sh "$out/dataset" "$out/training" 150
