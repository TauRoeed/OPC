#!/bin/bash
# Quick misspec noise sweep (small sets only).
# Purpose: add lower/higher residual noise points fast.
#
# Design:
# - residual family: SoftThresh
# - gamma: {0.25, 1, 4} (lower + higher than 0.5 baseline)
# - small N: {6.25k, 12.5k, 25k}
# - seeds: 300-304 (n=5)
# - methods: nll, opc, hybrid_seq_f0.5
# - cells: multiple matched-bias severities
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_noise_quick.log
STATUS=$LOGDIR/scaling_noise_quick.status

GPU_IDS="${GPU_IDS:-3}"
WORKERS="${WORKERS:-2}"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304)
SIZES=(6250 12500 25000)
METHODS=(nll opc hybrid_seq_f0.5)
ST_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
GAMMAS=(0.25 1 4)

# label|bias_config|bias_kept_target
CELLS=(
  "all85|high|0.85"
  "all72|high|0.72"
  "all25|high|0.25"
  "warp50|high/none/none|0.5"
  "warp72|high/none/none|0.72"
  "warp25|high/none/none|0.25"
)

run_cell_gamma() {
  local label="$1" bias="$2" bkt="$3" g="$4"
  local tag="scale_noisequick_st15_${label}_g${g}"
  echo "===== NOISE QUICK ${tag} bias=${bias} bkt=${bkt} gamma=${g} $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=${tag} started=$(date -Iseconds) gpu=$GPU_IDS workers=$WORKERS" > "$STATUS"
  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    --datasets ml \
    --train-sizes "${SIZES[@]}" --val-size 20000 \
    --shared-regression-size 50000 --nested-train-prefixes \
    --reward-data train --crossfit-folds 5 --n-trials 30 \
    --lr-range 1e-4 2e-3 --epochs-range 5 30 \
    --policy-losses dr --opc-gradient direct \
    --train-weights none --select-weights clip:10 --learn-logit-scale \
    --sampler random --skip-completed --slim --require-cuda \
    --stage development --emb-dir BPR/embeddings --out-dir artifacts/full_study \
    --methods "${METHODS[@]}" --seeds "${SEEDS[@]}" \
    --num-gpus 1 --max-workers "$WORKERS" --min-workers 1 \
    --policy-transform linear --bias-configs "$bias" --bias-kept-target "$bkt" \
    --residual-kind softthresh --residual-spec "$ST_SPEC" --residual-gamma "$g" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== NOISE QUICK END ${tag} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

: > "$LOG"
echo "===== SCALING NOISE QUICK START $(date -Iseconds) =====" | tee -a "$LOG"
for cell in "${CELLS[@]}"; do
  IFS='|' read -r label bias bkt <<<"$cell"
  for g in "${GAMMAS[@]}"; do
    run_cell_gamma "$label" "$bias" "$bkt" "$g" || true
  done
done
echo "===== SCALING NOISE QUICK DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds)" > "$STATUS"
