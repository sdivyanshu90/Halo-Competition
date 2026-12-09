#!/usr/bin/env bash
# Recreate and score the held-out benchmark on the Halo image.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: bash %s ADAPTER [NEW_OUTPUT_DIRECTORY]\n' "$0" >&2
    exit 2
fi

script_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
root=$(realpath "$script_dir/../..")
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
if [[ $# -eq 2 ]]; then
    out=$(realpath -m "$2")
    mkdir "$out"
else
    out=$(mktemp -d "${TMPDIR:-/tmp}/specwitness-challenge.XXXXXX")
fi

bash "$script_dir/evaluate-probes.sh" base challenge "$out/base" features
bash "$script_dir/evaluate-probes.sh" "$1" challenge "$out/adapter" features
python -m specwitness compare \
    --baseline "$out/base/ledger-73.jsonl" "$out/base/ledger-193.jsonl" "$out/base/ledger-911.jsonl" \
    --candidate "$out/adapter/ledger-73.jsonl" "$out/adapter/ledger-193.jsonl" "$out/adapter/ledger-911.jsonl" \
    > "$out/comparison.json"
cat "$out/comparison.json"
printf 'Benchmark output in %s\n' "$out"
