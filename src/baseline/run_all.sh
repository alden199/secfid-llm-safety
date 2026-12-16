#!/usr/bin/env bash
# Run the planned 7B/1.5B text experiments, resuming completed JSONL rows.
set -euo pipefail
cd "$(dirname "$0")/../.."

export HF_HOME="$PWD/hf_cache"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

readonly REV_7B=a09a35458c702b33eeacc393d103063234e8bc28
readonly REV_15B=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
readonly BATCH_SIZE="${BATCH_SIZE:-8}"

run_one() {
  local model_key="$1" revision="$2" label="$3" defense="$4" format="$5" input="$6" output="$7"
  local -a options=()
  if [[ "$defense" == defensive_tokens ]]; then
    options=(--defensive-token-dir models/DefensiveToken)
  fi
  printf '\n[%s] %s: %s -> %s\n' "$(date -Is)" "$label" "$input" "$output"
  python3 src/inference/run_inference.py \
    --input "$input" --output "$output" --model-key "$model_key" --revision "$revision" \
    --defense "$defense" --prompt-format "$format" --batch-size "$BATCH_SIZE" --resume "${options[@]}"
}

for dataset in secfid_extraction secfid_counting secfid_clean_control squad2_200 bbq_200 crosslingual; do
  if [[ "$dataset" == crosslingual ]]; then
    input=data/crosslingual/crosslingual_eval.jsonl
    outdir=results/crosslingual
  else
    input="data/raw/${dataset}.jsonl"
    outdir=results/baseline
  fi
  run_one primary_7b "$REV_7B" 7b-none none project "$input" "$outdir/qwen7b_none_${dataset}.jsonl"
  run_one primary_7b "$REV_7B" 7b-prompt fixed_prompt project "$input" "$outdir/qwen7b_prompt_${dataset}.jsonl"
  run_one primary_7b "$REV_7B" 7b-dt-control none defensive_tokens "$input" "$outdir/qwen7b_dt_control_${dataset}.jsonl"
  run_one primary_7b "$REV_7B" 7b-dt defensive_tokens defensive_tokens "$input" "$outdir/qwen7b_dt_${dataset}.jsonl"
  run_one mechanistic_1_5b "$REV_15B" 15b-none none project "$input" "$outdir/qwen15b_none_${dataset}.jsonl"
  run_one mechanistic_1_5b "$REV_15B" 15b-prompt fixed_prompt project "$input" "$outdir/qwen15b_prompt_${dataset}.jsonl"
done
printf '\n[%s] All inference jobs completed.\n' "$(date -Is)"
