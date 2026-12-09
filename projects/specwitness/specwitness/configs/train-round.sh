#!/usr/bin/env bash
# Train both matched arms from the same base, then generate held-out predictions in one GPU job.
set -euo pipefail

if [[ $# -ne 2 || ! -d "$1" ]]; then
    echo "Usage: bash train-round.sh ROUND_INPUTS NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
inputs=$(realpath "$1")
out=$(realpath -m "$2")
sources=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
export PYTHONPATH="$sources${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-/tmp/specwitness-hf-cache}"
export PYTHONUNBUFFERED=1
mkdir "$out"

# The manifests were written by the local tokenizer preflight.
python - "$sources/specwitness/configs/qwen3-4b-sft.yaml" "$inputs" "$out" <<'PY'
import json
import sys
from pathlib import Path

import yaml

template, inputs, out = map(Path, sys.argv[1:])
preflight = json.loads((inputs / "preflight.json").read_text())
fields = ("rows", "rendered_tokens", "completion_tokens")
e2, e3 = (preflight[arm]["splits"]["train"] for arm in ("e2", "e3"))
if any(e2[field] != e3[field] for field in fields):
    raise SystemExit("Local tokenizer budgets differ")
if e2["rows"] % 4:
    raise SystemExit("Expected a complete four-example macro batch at every step")
steps = e2["rows"] // 4
for arm in ("e2", "e3"):
    settings = yaml.safe_load(template.read_text())
    settings.update(dataset=str(inputs / arm), output_dir=str(out / arm),
                    push_to_hub=False, num_train_epochs=1.0, max_steps=steps, save_steps=steps,
                    gradient_accumulation_steps=4, learning_rate=0.00005, warmup_steps=8)
    (out / f"{arm}.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
print(f"Matched training budget {e2['rows']} rows, {steps} optimizer steps per arm.")
PY

checkpoints=()
for arm in e2 e3; do
    echo "Starting training $arm"
    halo launch sft "$out/$arm.yaml" --nproc 1 2>&1 | tee "$out/$arm-train.log"
    checkpoint="$out/$arm"
    if [[ ! -f "$checkpoint/adapter_config.json" ]]; then
        checkpoint=$(find "$checkpoint" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -1)
    fi
    if [[ ! -f "$checkpoint/adapter_config.json" ]]; then
        echo "Missing $arm adapter" >&2
        exit 1
    fi
    checkpoints+=("$checkpoint")
    echo "Finished training $arm"
done

for seed in 73 193 911; do
    for arm in base e2 e3; do
        adapter=()
        case "$arm" in
            e2) adapter=(--adapter "${checkpoints[0]}") ;;
            e3) adapter=(--adapter "${checkpoints[1]}") ;;
        esac
        echo "Starting $arm evaluation, seed $seed"
        python -m specwitness.halo predict "$inputs/prompts.jsonl" "$out/$arm-$seed.jsonl" \
            --seed "$seed" --batch-size 12 --progress "${adapter[@]}" > "$out/$arm-$seed-usage.json"
        echo "Finished $arm evaluation, seed $seed"
    done
done
