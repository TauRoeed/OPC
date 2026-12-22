#!/bin/bash
# One-shot docker study cell. Env:
#   GPU_IDS WORKERS RUN_TAG METHODS SEEDS SIZES
#   RESIDUAL_KIND RESIDUAL_SPEC RESIDUAL_GAMMA
#   BIAS_CONFIGS BIAS_KEPT_TARGET (optional)
#   STAGE (default development)
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

GPU_IDS="${GPU_IDS:?}"
WORKERS="${WORKERS:-2}"
RUN_TAG="${RUN_TAG:?}"
METHODS=(${METHODS:?})
SEEDS=(${SEEDS:?})
SIZES=(${SIZES:?})
RESIDUAL_KIND="${RESIDUAL_KIND:?}"
RESIDUAL_SPEC="${RESIDUAL_SPEC:?}"
RESIDUAL_GAMMA="${RESIDUAL_GAMMA:?}"
BIAS_CONFIGS="${BIAS_CONFIGS:-high}"
BIAS_KEPT_TARGET="${BIAS_KEPT_TARGET:-}"
STAGE="${STAGE:-development}"

LOG=$LOGDIR/scaling_${RUN_TAG}.log
STATUS=$LOGDIR/scaling_${RUN_TAG}.status

extra=()
if [[ -n "$BIAS_KEPT_TARGET" ]]; then
  extra+=(--bias-kept-target "$BIAS_KEPT_TARGET")
fi

: > "$LOG"
echo "running=${RUN_TAG} started=$(date -Iseconds) gpu=$GPU_IDS workers=$WORKERS" > "$STATUS"
echo "===== CELL ${RUN_TAG} gpu=$GPU_IDS $(date -Iseconds) =====" | tee -a "$LOG"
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
  --stage "$STAGE" --emb-dir BPR/embeddings --out-dir artifacts/full_study \
  --methods "${METHODS[@]}" --seeds "${SEEDS[@]}" \
  --num-gpus 1 --max-workers "$WORKERS" --min-workers 1 \
  --policy-transform linear --bias-configs "$BIAS_CONFIGS" \
  --residual-kind "$RESIDUAL_KIND" --residual-spec "$RESIDUAL_SPEC" \
  --residual-gamma "$RESIDUAL_GAMMA" \
  "${extra[@]}" \
  --run-tag "$RUN_TAG" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "===== CELL END ${RUN_TAG} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=$rc" > "$STATUS"
exit "$rc"
