#!/usr/bin/env bash
# Score each finished prediction file as it arrives. Keep the evaluator bundle local.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! -d "$1" || ! -d "$2" ]]; then
    echo "Usage: bash score-benchmark.sh LOCAL_BUNDLE LOCAL_RESULTS_DIRECTORY [adapter|e2|e3]" >&2
    exit 2
fi

sources=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
export PYTHONPATH="$sources${PYTHONPATH:+:$PYTHONPATH}"
results=$2
arm_name="${3:-adapter}"
case "$arm_name" in
    adapter) suffix= ;;
    e2|e3) suffix="-$arm_name" ;;
    *) echo "Unknown benchmark arm $arm_name" >&2; exit 2 ;;
esac
python_bin="${SPECWITNESS_PYTHON:-python3}"
baseline=()
candidate=()

for seed in 73 193 911; do
    for arm in base "$arm_name"; do
        prefix="$results/$arm-$seed"
        if [[ -s "$prefix.jsonl" && -s "$prefix-usage.json" && ! -s "$prefix-score.json" ]]; then
            "$python_bin" -m specwitness evaluate "$1" --split dev --budget 3 \
                --predictions "$prefix.jsonl" --details "$prefix-evidence.jsonl" > "$prefix-score.json"
        fi
    done
    if [[ -s "$results/base-$seed-score.json" && -s "$results/$arm_name-$seed-score.json" ]]; then
        baseline+=("$results/base-$seed-evidence.jsonl")
        candidate+=("$results/$arm_name-$seed-evidence.jsonl")
    fi
done

if (("${#baseline[@]}" > 0)); then
    "$python_bin" -m specwitness compare --baseline "${baseline[@]}" --candidate "${candidate[@]}" \
        > "$results/paired-comparison$suffix.json"
fi

"$python_bin" - "$results" "$arm_name" "$suffix" <<'PY'
import json
import sys
from pathlib import Path

results = Path(sys.argv[1])
arm_name, suffix = sys.argv[2:]
lines = [
    "# Held-out development benchmark",
    "",
    "Both models receive the same prompt and three-test budget.",
    "",
    "| Model | Seed | Regressions detected | False accusations | Malformed | Generated tokens |",
    "|---|---:|---:|---:|---:|---:|",
]
for seed in (73, 193, 911):
    for arm in ("base", arm_name):
        prefix = results / f"{arm}-{seed}"
        score = prefix.with_name(prefix.name + "-score.json")
        if not score.is_file() or not score.stat().st_size:
            lines.append(f"| {arm} | {seed} | Pending | — | — | — |")
            continue
        metrics = json.loads(score.read_text())["metrics"]
        usage = json.loads(prefix.with_name(prefix.name + "-usage.json").read_text())
        detected = f"{metrics['detected_tasks']}/{metrics['regression_tasks']}"
        false = f"{metrics['false_accusations']}/{metrics['correct_tasks']}"
        lines.append(f"| {arm} | {seed} | {detected} | {false} | "
                     f"{metrics['malformed_responses']} | {usage['generated_tokens']:,} |")

comparison = results / f"paired-comparison{suffix}.json"
if comparison.is_file():
    paired = json.loads(comparison.read_text())
    lines += ["", f"Paired seeds complete {paired['paired_seeds']}/3."]
    for title, name in (("Detection change", "detection"), ("False accusation change", "false_accusations")):
        metric = paired[name]
        low, high = metric["group_bootstrap_95"]
        lines.append(f"- {title} {100 * metric['delta']:+.1f} pp. "
                     f"95% group bootstrap interval {100 * low:+.1f} to {100 * high:+.1f} pp.")

output = "\n".join(lines) + "\n"
temporary = results / f"scoreboard{suffix}.md.tmp"
temporary.write_text(output)
temporary.replace(results / f"scoreboard{suffix}.md")
print(output, end="")
PY
