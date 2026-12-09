#!/usr/bin/env bash
# Recreate the development benchmark on the Halo Blackwell image from pinned inputs.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: bash %s NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi
root=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
out=$(realpath -m "$1")
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
mkdir "$out"
mkdir "$out/inputs"

python -m specwitness generate "$out/expanded" --seed 173 --groups 12 --expanded-training
python -m specwitness generate "$out/pilot" --seed 173 --groups 12
python -m specwitness.probe_benchmark prepare "$out/expanded" "$out/fit" --split train --features
python -m specwitness.probe_benchmark prepare "$out/pilot" "$out/dev" --split dev --features
python -m specwitness.halo prepare "$out/fit/fit.jsonl" "$out/fit/validation.jsonl" "$out/inputs/dataset" \
    > "$out/inputs/preflight.json"
cp "$out/dev/prompts.jsonl" "$out/inputs/prompts.jsonl"

bash "$root/specwitness/configs/probe-round.sh" "$out/inputs" "$out/predictions" features
python -m specwitness.probe_report "$out/pilot" "$out/dev" "$out/predictions" --features
cat "$out/predictions/scoreboard.md"
