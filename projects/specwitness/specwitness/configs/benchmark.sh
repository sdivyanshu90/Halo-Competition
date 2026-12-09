#!/usr/bin/env bash
# Score predictions locally after this remote job, keeping evaluator fixtures outside the job.
set -euo pipefail

if [[ $# -ne 3 || ! -s "$1" || ! -f "$2/adapter_config.json" ]]; then
    echo "Usage: bash benchmark.sh PROMPTS_JSONL ADAPTER_DIRECTORY NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi

sources=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
export PYTHONPATH="$sources${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-/tmp/specwitness-hf-cache}"
mkdir "$3"

for seed in 73 193 911; do
    for arm in base adapter; do
        args=()
        if [[ "$arm" == adapter ]]; then
            args=(--adapter "$2")
        fi
        echo "Starting $arm, seed $seed"
        python -m specwitness.halo predict "$1" "$3/$arm-$seed.jsonl" \
            --seed "$seed" --batch-size 12 --progress "${args[@]}" > "$3/$arm-$seed-usage.json"
        echo "Finished $arm, seed $seed"
    done
done
