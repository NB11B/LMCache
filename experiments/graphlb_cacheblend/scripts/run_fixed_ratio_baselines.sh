#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/work/lmcache-graphlb/LMCache-cu130}"
cd "$PROJECT_ROOT"

source experiments/graphlb_cacheblend/activate_laptop_env.sh wsl-cu130-runtime

export MODEL_NAME="${MODEL_NAME:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
export REPEAT_COUNT="${REPEAT_COUNT:-8}"
export BASELINE_CYCLES="${BASELINE_CYCLES:-25}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.60}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
export LMCACHE_DISABLE_BANNER="${LMCACHE_DISABLE_BANNER:-1}"

RATIOS=(0.05 0.10 0.15 0.20 0.30 0.40)
OUTPUT_DIR="outputs/graphlb_cacheblend/baselines/fixed_ratio"
EVIDENCE_DIR="experiments/graphlb_cacheblend/evidence/fixed_ratio_baselines"
mkdir -p "$OUTPUT_DIR" "$EVIDENCE_DIR"

echo "Model: $MODEL_NAME"
echo "Repeat count: $REPEAT_COUNT"
echo "Baseline cycles: $BASELINE_CYCLES"
echo "GPU memory utilization: $GPU_MEMORY_UTILIZATION"
echo "Max model length: $MAX_MODEL_LEN"

SUMMARY_ARGS=()

for ratio in "${RATIOS[@]}"; do
  run_id="cacheblend_${ratio}"
  metrics_path="$OUTPUT_DIR/${run_id}.metrics.jsonl"
  log_path="$OUTPUT_DIR/${run_id}.log"
  echo "=== RUN $run_id ==="
  python experiments/graphlb_cacheblend/scripts/laptop_fixed_ratio_baseline.py \
    --mode cacheblend \
    --ratio "$ratio" \
    --cycles "$BASELINE_CYCLES" \
    --metrics-jsonl "$metrics_path" \
    2>&1 | tee "$log_path"

  if grep -Eqi \
    'Pin count of MemoryObj.*negative|Double unpin|invalid pointer|segmentation fault|core dumped|Traceback' \
    "$log_path"; then
    echo "FAIL: memory-lifecycle or native-crash marker found in $log_path"
    exit 1
  fi

  SUMMARY_ARGS+=(--run "${run_id}:cacheblend:${ratio}:${metrics_path}:${log_path}")
done

run_id="full_prefill"
metrics_path="$OUTPUT_DIR/${run_id}.metrics.jsonl"
log_path="$OUTPUT_DIR/${run_id}.log"
echo "=== RUN $run_id ==="
python experiments/graphlb_cacheblend/scripts/laptop_fixed_ratio_baseline.py \
  --mode full-prefill \
  --cycles "$BASELINE_CYCLES" \
  --metrics-jsonl "$metrics_path" \
  2>&1 | tee "$log_path"

if grep -Eqi \
  'Pin count of MemoryObj.*negative|Double unpin|invalid pointer|segmentation fault|core dumped|Traceback' \
  "$log_path"; then
  echo "FAIL: memory-lifecycle or native-crash marker found in $log_path"
  exit 1
fi

SUMMARY_ARGS+=(--run "${run_id}:full-prefill:full:${metrics_path}:${log_path}")

python experiments/graphlb_cacheblend/scripts/summarize_fixed_ratio_baselines.py \
  "${SUMMARY_ARGS[@]}" \
  --output-dir "$EVIDENCE_DIR"

{
  printf '%s\n' '# Fixed-Ratio CacheBlend Baselines'
  printf '\n'
  printf 'Runtime checkpoint: %s\n' 'graphlb-cacheblend-cu130-runtime-validated-v1'
  printf 'Model: %s\n' "$MODEL_NAME"
  printf 'Prompt sequence: %s cycles x 6 variants\n' "$BASELINE_CYCLES"
  printf 'Seed: %s\n' '173'
  printf 'Ratios: %s\n' "${RATIOS[*]}"
  printf '%s\n' 'Full prefill: included'
} > "$EVIDENCE_DIR/README.md"
echo "Baseline evidence written to $EVIDENCE_DIR"
