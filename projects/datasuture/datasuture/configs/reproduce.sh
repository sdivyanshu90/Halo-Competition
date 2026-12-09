#!/usr/bin/env bash
# The CPU pilot and deterministic baselines need only requirements.txt.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "Usage: bash datasuture/configs/reproduce.sh NEW_OUTPUT" >&2
    exit 2
fi
out=$(realpath -m "$1")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir "$out"
python -m datasuture generate "$out/pilot"
python -m datasuture fresh "$out/fresh"
python -m datasuture challenge "$out/challenge"
for bundle in pilot fresh challenge; do
    python -m datasuture validate "$out/$bundle" > "$out/$bundle-validation.json"
done
for bundle in fresh challenge; do
    python -m datasuture audit "$out/pilot" --against "$out/$bundle" > "$out/$bundle-audit.json"
done
for baseline in identity schema rewrite grammar; do
    python -m datasuture evaluate "$out/pilot" "$out/dev-$baseline.jsonl" --split dev \
        --baseline "$baseline" > "$out/dev-$baseline.json"
done
for split in test fresh challenge; do
    bundle="$split"
    if [[ "$split" == test ]]; then bundle=pilot; fi
    for baseline in rewrite grammar; do
        python -m datasuture evaluate "$out/$bundle" "$out/$split-$baseline.jsonl" --split "$split" \
            --baseline "$baseline" > "$out/$split-$baseline.json"
    done
done
python -m datasuture compare --baseline "$out/dev-schema.jsonl" --candidate "$out/dev-rewrite.jsonl" \
    > "$out/dev-rewrite-v-schema.json"
