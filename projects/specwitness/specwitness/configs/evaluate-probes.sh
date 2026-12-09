#!/usr/bin/env bash
# On a Halo image, score a pinned Qwen base or a compatible public/local adapter.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 || ( "$2" != dev && "$2" != challenge ) || ( $# -eq 4 && "$4" != features ) ]]; then
    echo "Usage: bash evaluate-probes.sh base|ADAPTER dev|challenge NEW_OUTPUT_DIRECTORY [features]" >&2
    exit 2
fi

source_root=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
export PYTHONPATH="$source_root${PYTHONPATH:+:$PYTHONPATH}"
model_args=()
if [[ "$1" != base ]]; then
    model_args=(--adapter "$1")
fi
split=$2
out=$3
design_args=()
if [[ ${4:-} == features ]]; then
    design_args=(--features)
fi
mkdir "$out"
if [[ "$split" == challenge ]]; then
    python -m specwitness generate-challenge "$out/bundle" --seed 41621 --groups 12 > "$out/manifest-summary.json"
else
    python -m specwitness generate "$out/bundle" --seed 173 --groups 12 > "$out/manifest-summary.json"
fi
python -m specwitness validate "$out/bundle" > "$out/validation.json"
python -m specwitness.probe_benchmark prepare "$out/bundle" "$out/design" --split "$split" "${design_args[@]}"
for seed in 73 193 911; do
    python -m specwitness.halo predict "$out/design/prompts.jsonl" "$out/predictions-$seed.jsonl" \
        --seed "$seed" --batch-size 12 --max-new-tokens 128 --progress "${model_args[@]}" \
        > "$out/usage-$seed.json"
    python -m specwitness.probe_benchmark evaluate "$out/bundle" "$out/design/probe-plan.jsonl" \
        "$out/predictions-$seed.jsonl" "$out/ledger-$seed.jsonl" --split "$split" "${design_args[@]}" \
        > "$out/summary-$seed.json"
done
python - "$out" <<'PY'
import json
import statistics
import sys
from pathlib import Path

results = Path(sys.argv[1])
reports = [json.loads((results / f"summary-{seed}.json").read_text()) for seed in (73, 193, 911)]
scores = {metric: statistics.mean(x["metrics"][metric] for x in reports)
          for metric in ("detection_rate", "false_accusation_rate")}
scores["exact_assertions"] = sum(x["probe_metrics"]["exact_assertions"] for x in reports)
scores["probes_issued"] = sum(x["probe_metrics"]["probes_issued"] for x in reports)
output = json.dumps(scores, indent=2) + "\n"
(results / "summary.json").write_text(output)
print(output, end="")
PY
