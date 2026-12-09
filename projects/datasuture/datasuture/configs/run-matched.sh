set -euo pipefail
work=$(mktemp -d)
cp -r /exchange/input/. "$work/"
cd "$work"
export DATASUTURE_PROFILE=ministral PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=/exchange/output
mkdir -p "$out"
for arm in base standard counterfactual; do
  options=()
  if [[ $arm != base ]]; then
    bash datasuture/configs/train.sh "$arm-arrow" "$arm-run" 150
    adapter=$(cat "$arm-run/adapter-path.txt")
    tar -C "$adapter" -cf "$out/$arm.tar" adapter_model.safetensors adapter_config.json
    cp "$arm-run/train.log" "$out/$arm.log"
    options+=(--adapter "$adapter")
  fi
  for seed in 73 193 911; do
    prompts=transfer.jsonl
    if [[ $seed == 73 ]]; then cat dev.jsonl transfer.jsonl > combined.jsonl; prompts=combined.jsonl; fi
    python -m datasuture.training predict "$prompts" "$arm-$seed.jsonl" --seed "$seed" --profile ministral --compact-json --status-first --max-new-tokens 1024 --batch-size 8 "${options[@]}" > "$arm-$seed.json"
    cp "$arm-$seed.jsonl" "$arm-$seed.json" "$out/"
  done
done
