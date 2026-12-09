#!/usr/bin/env bash
# Generate the frozen benchmark and score one model across the three evaluation seeds.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash datasuture/configs/evaluate.sh base|ADAPTER dev|test|fresh|challenge|transfer NEW_OUTPUT [SEED]" >&2
    exit 2
fi
model="$1"
split="$2"
out=$(realpath -m "$3")
if [[ -d "$model" ]]; then model=$(realpath "$model"); fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "$split" in
    dev|test) generator=generate ;;
    fresh|challenge|transfer) generator=$split ;;
    *) exit 2 ;;
esac
mkdir "$out"
if [[ "$split" == transfer ]]; then
    python -m datasuture.transfer prompts "$out/prompts.jsonl"
else
    python -m datasuture "$generator" "$out/bundle"
    python -m datasuture prompts "$out/bundle" "$out/prompts.jsonl" --split "$split"
fi
options=()
if [[ "$model" != base ]]; then options+=(--adapter "$model"); fi
if [[ ${DATASUTURE_PROFILE:-qwen} == ministral ]]; then
    options+=(--compact-json --max-new-tokens 1024 --batch-size 8)
fi
seeds=(73 193 911)
if [[ $# -eq 4 ]]; then seeds=("$4"); fi
for seed in "${seeds[@]}"; do
    python -m datasuture.training predict "$out/prompts.jsonl" "$out/predictions-$seed.jsonl" \
        --profile "${DATASUTURE_PROFILE:-qwen}" --seed "$seed" "${options[@]}" > "$out/usage-$seed.json"
    if [[ "$split" == transfer ]]; then
        python -m datasuture.transfer evaluate "$out/predictions-$seed.jsonl" > "$out/metrics-$seed.json"
        continue
    fi
    python -m datasuture evaluate "$out/bundle" "$out/scores-$seed.jsonl" --split "$split" \
        --predictions "$out/predictions-$seed.jsonl" > "$out/metrics-$seed.json"
done
