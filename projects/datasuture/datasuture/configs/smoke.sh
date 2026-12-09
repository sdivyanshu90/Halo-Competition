#!/usr/bin/env bash
# Run within the official Halo image. Mount prompts and the prepared tiny DatasetDict.
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "Usage: bash datasuture/configs/smoke.sh DATASET TRAIN_PROMPTS DEV_PROMPTS NEW_OUTPUT" >&2
    exit 2
fi
dataset=$(realpath "$1")
train_prompts=$(realpath "$2")
dev_prompts=$(realpath "$3")
out=$(realpath -m "$4")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir "$out"
for split in train dev; do
    prompts="$train_prompts"
    if [[ "$split" == dev ]]; then prompts="$dev_prompts"; fi
    python -m datasuture.training predict "$prompts" "$out/base-$split.jsonl" --profile "${DATASUTURE_PROFILE:-qwen}" --seed 73 \
        > "$out/base-$split-usage.json"
done
bash datasuture/configs/train.sh "$dataset" "$out/train" 20
adapter=$(cat "$out/train/adapter-path.txt")
for split in train dev; do
    prompts="$train_prompts"
    if [[ "$split" == dev ]]; then prompts="$dev_prompts"; fi
    python -m datasuture.training predict "$prompts" "$out/adapter-$split.jsonl" --profile "${DATASUTURE_PROFILE:-qwen}" --seed 73 \
        --adapter "$adapter" > "$out/adapter-$split-usage.json"
done
