#!/bin/bash
# Scaling Phase 1 — N-probe (after A1–A4).
# Staged N∈{25k,100k,400k}; n_trials=60 (A4 K2); nested + A2 pins; GPU2 only.
# Worlds: R* γ∈{0,0.5,2} then well-spec bias=none γ=0.
# Does NOT splice A4 cells into the nested curve (A4 N_max=400k same stage,
# but adding 100k would re-run arms; keep A4 as HPO evidence only).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_phase1.log
STATUS=$LOGDIR/scaling_phase1.status

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU2 busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

GPU_IDS="${GPU_IDS:-2}"
RSTAR_SPEC='s=1,m=4,psi=tanh'
SEEDS=(100 101 102 103 104)
SIZES=(25000 100000 400000)
METHODS=(nll opc hybrid_seq_f0.5)

COMMON=(
  --datasets ml
  --train-sizes "${SIZES[@]}"
  --val-size 20000
  --shared-regression-size 50000
  --nested-train-prefixes
  --reward-data train --crossfit-folds 5
  --n-trials 60
  --lr-range 1e-4 2e-3
  --epochs-range 5 30
  --policy-losses dr
  --opc-gradient direct
  --train-weights none
  --select-weights clip:10
  --learn-logit-scale
  --sampler random
  --skip-completed
  --slim
  --require-cuda
  --stage development
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --methods "${METHODS[@]}"
  --seeds "${SEEDS[@]}"
  --num-gpus 1
  --max-workers 1
  --min-workers 1
  --policy-transform linear
)

run_world() {
  local tag="$1"; shift
  local label="$1"; shift
  {
    echo "===== PHASE1 ${label} tag=${tag} $(date -Iseconds) ====="
    echo "GPU_IDS=$GPU_IDS sizes=${SIZES[*]} n_trials=60 methods=${METHODS[*]} seeds=${SEEDS[*]}"
  } | tee -a "$LOG"
  echo "running=${tag} started=$(date -Iseconds)" > "$STATUS"

  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=64g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" \
    "$@" \
    --run-tag "$tag" \
    2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== PHASE1 ${label} END rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

{
  echo "===== SCALING PHASE1 START $(date -Iseconds) ====="
  echo "plan=SCALING_LAWS_RUN_PLAN.md v1.1 stage1 N∈{25k,100k,400k}"
  echo "A4 K2 → n_trials=60; A3-0 → revised V_lin_lik; nested+A2 pins"
} | tee -a "$LOG"

# Order: strongest ID first (γ=2), then γ=0 / γ=0.5, then well-spec control.
run_world scale_p1_rstar_g2 "R*_g2" \
  --bias-configs high \
  --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 2

run_world scale_p1_rstar_g0 "R*_g0" \
  --bias-configs high \
  --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0

run_world scale_p1_rstar_g0.5 "R*_g0.5" \
  --bias-configs high \
  --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0.5

# Well-spec sanity: bias=none, residual off (γ=0).
run_world scale_p1_wellspec "wellspec_none" \
  --bias-configs none \
  --residual-kind none --residual-gamma 0

echo "===== SCALING PHASE1 ALL WORLDS DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=0" > "$STATUS"
