#!/usr/bin/env bash
# Score the returned smoke predictions locally using the untouched evaluator.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: bash datasuture/configs/score-smoke.sh PILOT_BUNDLE RETURNED_RESULTS NEW_SCORES" >&2
    exit 2
fi
bundle=$(realpath "$1")
predictions=$(realpath "$2")
out=$(realpath -m "$3")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir "$out"
for split in train dev; do
    for arm in base adapter; do
        python -m datasuture evaluate "$bundle" "$out/$arm-$split.jsonl" --split "$split" \
            --groups 1 --predictions "$predictions/$arm-$split.jsonl" > "$out/$arm-$split.json"
    done
    python -m datasuture compare --baseline "$out/base-$split.jsonl" --candidate "$out/adapter-$split.jsonl" \
        > "$out/compare-$split.json"
done
