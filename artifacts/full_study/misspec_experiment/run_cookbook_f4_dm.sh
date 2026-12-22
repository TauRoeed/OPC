#!/bin/bash
# Cookbook F4 with real DM arm: SoftAND γ=2, bias=high, N=100k, seeds 300–309.
# Linear + mlp64, methods {nll, opc, dm}.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/cookbook_f4_dm.log

SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
SEEDS=(300 301 302 303 304 305 306 307 308 309)
GPU_IDS="${GPU_IDS:-0,1}"

COMMON=(
  --datasets ml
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
  --bias-configs high
  --skip-completed
  --slim
  --require-cuda
  --stage confirmatory
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --methods nll opc dm
  --seeds "${SEEDS[@]}"
  --residual-kind softand
  --residual-spec "$SOFTAND_SPEC"
  --residual-gamma 2
  --num-gpus 2
  --max-workers 2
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
  echo "===== COOKBOOK F4 DM $(date -Iseconds) ====="
  run_tag cookbook_f4_softand_g2_lin --policy-transform linear
  run_tag cookbook_f4_softand_g2_mlp64 --policy-transform linear+mlp --mlp-hidden 64
  echo "===== COOKBOOK F4 DM DONE $(date -Iseconds) ====="
} >>"$LOG" 2>&1
