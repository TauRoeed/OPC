#!/bin/bash
# Held-out ML interpolant cells (pre-registered; not in MVP 8).
# SoftAND γ=1 high, SoftAND γ=2 none, Rstar γ=0.5 none — lin + mlp64.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/cookbook_heldout_ml_lock.log
mkdir -p "$ROOT/logs"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -ra _GARR <<< "$GPU_IDS"
NGPU=${#_GARR[@]}
NWORK="${NWORK:-$NGPU}"

SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
RSTAR_SPEC='s=1,m=4,psi=tanh'
SEEDS=(320 321 322 323 324 325 326 327 328 329)

COMMON=(
  --datasets ml
  --emb-dir BPR/embeddings
  --train-sizes 100000
  --val-size 20000
  --n-trials 20
  --policy-losses dr
  --opc-gradient direct
  --train-weights none
  --select-weights clip:10
  --learn-logit-scale
  --sampler random
  --lr-range 1e-4 2e-3
  --epochs-range 5 30
  --skip-completed
  --slim
  --require-cuda
  --stage confirmatory
  --out-dir artifacts/full_study
  --methods nll opc dm
  --num-gpus "$NGPU"
  --max-workers "$NWORK"
  --min-workers 1
)

run_tag() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=64g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --run-tag "$tag" "$@" 2>&1 | tee -a "$LOG"
  echo "===== END $tag rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

{
  echo "===== COOKBOOK HELDOUT ML $(date -Iseconds) ====="
  run_tag cookbook_heldout_softand_g1_high_lin \
    --seeds "${SEEDS[@]}" --bias-configs high \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 1 \
    --policy-transform linear
  run_tag cookbook_heldout_softand_g1_high_mlp64 \
    --seeds "${SEEDS[@]}" --bias-configs high \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 1 \
    --policy-transform linear+mlp --mlp-hidden 64
  run_tag cookbook_heldout_softand_g2_none_lin \
    --seeds "${SEEDS[@]}" --bias-configs none \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 2 \
    --policy-transform linear
  run_tag cookbook_heldout_softand_g2_none_mlp64 \
    --seeds "${SEEDS[@]}" --bias-configs none \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 2 \
    --policy-transform linear+mlp --mlp-hidden 64
  run_tag cookbook_heldout_rstar_g0p5_none_lin \
    --seeds "${SEEDS[@]}" --bias-configs none \
    --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0.5 \
    --policy-transform linear
  run_tag cookbook_heldout_rstar_g0p5_none_mlp64 \
    --seeds "${SEEDS[@]}" --bias-configs none \
    --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0.5 \
    --policy-transform linear+mlp --mlp-hidden 64
  echo "===== COOKBOOK HELDOUT ML HPO DONE $(date -Iseconds) ====="
} 2>&1 | tee -a "$LOG"
