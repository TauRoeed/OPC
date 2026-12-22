#!/bin/bash
# Scaling Phase 1 fill — densify nested ladder AFTER stage-1 (N_max=400k).
#
# Nested invariant: pool = reg + N_max + val. Stage-1 used N_max=400k, so fill
# sizes must keep N_max=400k (6.25/12.5/50/200k) on the SAME run-tags with
# --skip-completed. Do NOT add 800k here — that needs a separate N_max=800k
# ladder (see run_scaling_phase1_fill800.sh).
#
# Order: γ=0, γ=0.5 (bracket N★), then γ=2 (low-N), then wellspec.
# GPU2 only.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_phase1_fill.log
STATUS=$LOGDIR/scaling_phase1_fill.status

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU2 busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

GPU_IDS="${GPU_IDS:-2}"
RSTAR_SPEC='s=1,m=4,psi=tanh'
SEEDS=(100 101 102 103 104)
# Keep N_max=400k identical to stage-1 so new Ns are true prefixes of same pool.
SIZES=(6250 12500 25000 50000 100000 200000 400000)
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
    echo "===== PHASE1_FILL ${label} tag=${tag} $(date -Iseconds) ====="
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
  echo "===== PHASE1_FILL ${label} END rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

{
  echo "===== SCALING PHASE1 FILL START $(date -Iseconds) ====="
  echo "plan=SCALING_LAWS_RUN_PLAN.md fill N∈{6.25,12.5,50,200}k N_max=400k same tags"
  echo "order: γ=0, γ=0.5, γ=2, wellspec"
} | tee -a "$LOG"

run_world scale_p1_rstar_g0 "R*_g0" \
  --bias-configs high \
  --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0

run_world scale_p1_rstar_g0.5 "R*_g0.5" \
  --bias-configs high \
  --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0.5

run_world scale_p1_rstar_g2 "R*_g2" \
  --bias-configs high \
  --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 2

run_world scale_p1_wellspec "wellspec_none" \
  --bias-configs none \
  --residual-kind none --residual-gamma 0

echo "===== SCALING PHASE1 FILL ALL WORLDS DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=0" > "$STATUS"
