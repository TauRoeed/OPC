#!/bin/bash
# Novelty bet-1 confirmatory: energy-matched DiD at N=100k, bias=none.
# Set GAMMA_RSTAR / GAMMA_SOFTAND / GAMMA_SOFTTHRESH from novelty_oracle_ladder.md
# Usage:
#   GPU_IDS=0 GAMMA_RSTAR=1.0 GAMMA_SOFTAND=0.5 GAMMA_SOFTTHRESH=0.5 \
#     bash run_novelty_matched_did.sh
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

GPU_IDS="${GPU_IDS:?}"
GAMMA_RSTAR="${GAMMA_RSTAR:?}"
GAMMA_SOFTAND="${GAMMA_SOFTAND:-0.5}"
GAMMA_SOFTTHRESH="${GAMMA_SOFTTHRESH:-}"
WORKERS="${WORKERS:-2}"
SEEDS=(320 321 322 323 324 325 326 327 328 329)
SIZES=(100000)
RSTAR_SPEC='s=1,m=4,psi=tanh,proj_tag=default,norm=v2'
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
ST_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'

run_one() {
  local tag="$1" kind="$2" spec="$3" gamma="$4"
  local LOG=$LOGDIR/scaling_${tag}.log
  local STATUS=$LOGDIR/scaling_${tag}.status
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
  if [[ "${used:-0}" -gt 500 ]]; then
    echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
    return 1
  fi
  : > "$LOG"
  echo "running=${tag} started=$(date -Iseconds) gpu=$GPU_IDS" > "$STATUS"
  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    --datasets ml --train-sizes "${SIZES[@]}" --val-size 20000 \
    --shared-regression-size 50000 --nested-train-prefixes \
    --reward-data train --crossfit-folds 5 --n-trials 60 \
    --lr-range 1e-4 2e-3 --epochs-range 5 30 \
    --policy-losses dr --opc-gradient direct \
    --train-weights none --select-weights clip:10 --learn-logit-scale \
    --sampler random --skip-completed --slim --require-cuda \
    --stage development --emb-dir BPR/embeddings --out-dir artifacts/full_study \
    --methods nll opc --seeds "${SEEDS[@]}" \
    --num-gpus 1 --max-workers "$WORKERS" --min-workers 1 \
    --policy-transform linear --bias-configs none \
    --residual-kind "$kind" --residual-spec "$spec" --residual-gamma "$gamma" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "done_all=$(date -Iseconds) rc=$rc" > "$STATUS"
  return "$rc"
}

run_one "nov_geom_rstar_v2_g${GAMMA_RSTAR}_biasnone" rstar "$RSTAR_SPEC" "$GAMMA_RSTAR"
run_one "nov_geom_softand_g${GAMMA_SOFTAND}_biasnone" softand "$SOFTAND_SPEC" "$GAMMA_SOFTAND"
if [[ -n "$GAMMA_SOFTTHRESH" ]]; then
  run_one "nov_geom_st15_g${GAMMA_SOFTTHRESH}_biasnone" softthresh "$ST_SPEC" "$GAMMA_SOFTTHRESH"
fi
echo "===== MATCHED DiD DONE $(date -Iseconds) ====="
