#!/usr/bin/env bash
# From the Halo image, evaluate the pinned base model or a compatible LoRA adapter.
set -euo pipefail

if [[ $# -ne 3 || ( "$2" != dev && "$2" != test ) ]]; then
    echo "Usage: bash evaluate.sh base|ADAPTER dev|test NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi

sources=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
export PYTHONPATH="$sources${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-/tmp/specwitness-hf-cache}"
adapter=()
if [[ "$1" != base ]]; then
    adapter=(--adapter "$1")
fi
split=$2
out=$3
mkdir "$out"

python -m specwitness generate "$out/bundle" --seed 173 --groups 12 > "$out/bundle-summary.json"
python -m specwitness validate "$out/bundle" > "$out/validation.json"
python -m specwitness audit "$out/bundle" > "$out/audit.json"
python -m specwitness prompts "$out/bundle" "$out/prompts.jsonl" --split "$split" --budget 3 --strong

for seed in 73 193 911; do
    python -m specwitness.halo predict "$out/prompts.jsonl" "$out/predictions-$seed.jsonl" \
        --seed "$seed" --batch-size 12 --progress "${adapter[@]}" > "$out/usage-$seed.json"
    python -m specwitness evaluate "$out/bundle" --split "$split" --budget 3 \
        --predictions "$out/predictions-$seed.jsonl" --details "$out/details-$seed.jsonl" \
        > "$out/summary-$seed.json"
done

python - "$out" <<'PY'
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
scores = [json.loads((root / f"summary-{seed}.json").read_text())["metrics"]
          for seed in (73, 193, 911)]
aggregate = {}
for metric in ("detection_rate", "false_accusation_rate", "wrong_expected_rate_per_unique_valid_input"):
    values = [score[metric] for score in scores]
    aggregate[metric] = {
        "per_seed": values,
        "mean": statistics.mean(values) if None not in values else None,
        "sample_sd": statistics.stdev(values) if None not in values else None,
    }
output = json.dumps(aggregate, indent=2) + "\n"
(root / "summary.json").write_text(output)
print(output, end="")
PY
