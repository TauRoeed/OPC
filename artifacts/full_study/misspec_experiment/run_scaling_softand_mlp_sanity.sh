#!/bin/bash
# SoftAND × MLP sanity — does linear OPC/NLL pattern transfer under capacity?
# Usage: GAMMA=0.5 HIDDEN=64 GPU_IDS=0 bash run_scaling_softand_mlp_sanity.sh
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

GPU_IDS="${GPU_IDS:-0}"
GAMMA="${GAMMA:?0.5|2}"
HIDDEN="${HIDDEN:?64|256}"
WORKERS="${WORKERS:-2}"
N_TRIALS="${N_TRIALS:-60}"

TAG="scale_sm_softand_g${GAMMA}_mlp${HIDDEN}"
LOG=$LOGDIR/scaling_${TAG}.log
STATUS=$LOGDIR/scaling_${TAG}.status
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
SEEDS=(300 301 302 303 304 305 306 307 308 309)
SIZES=(6250 25000 100000)

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

: > "$LOG"
echo "running=${TAG} started=$(date -Iseconds) gpu=$GPU_IDS workers=$WORKERS hidden=$HIDDEN" > "$STATUS"
echo "===== SOFTAND MLP SANITY ${TAG} $(date -Iseconds) =====" | tee -a "$LOG"
set +e
docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
  -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
  -v /home/roee/git-repos/OPC:/app -w /app \
  opc:gpu -m training.run_full_study_parallel \
  --datasets ml --train-sizes "${SIZES[@]}" --val-size 20000 \
  --shared-regression-size 50000 --nested-train-prefixes \
  --reward-data train --crossfit-folds 5 --n-trials "$N_TRIALS" \
  --lr-range 1e-4 2e-3 --epochs-range 5 30 \
  --policy-losses dr --opc-gradient direct \
  --train-weights none --select-weights clip:10 --learn-logit-scale \
  --sampler random --skip-completed --slim --require-cuda \
  --stage development --emb-dir BPR/embeddings --out-dir artifacts/full_study \
  --methods nll opc hybrid_seq_f0.5 --seeds "${SEEDS[@]}" \
  --num-gpus 1 --max-workers "$WORKERS" --min-workers 1 \
  --policy-transform linear+mlp --mlp-hidden "$HIDDEN" \
  --bias-configs high \
  --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma "$GAMMA" \
  --run-tag "$TAG" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "===== SOFTAND MLP SANITY END ${TAG} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=$rc" > "$STATUS"
exit "$rc"
