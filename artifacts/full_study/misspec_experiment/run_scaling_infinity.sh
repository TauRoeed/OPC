#!/bin/bash
# Infinity / convergence — locked HPO (n_trials=1), no Optuna sweep.
# SoftAND: N∈{800k,1.6M,3.2M} (400k already on identifying ladders).
# SoftThresh: N=3.2M only (400k–1.6M already in p2b1600_st15_*).
#
# Usage:
#   FAMILY=softand GAMMA=2 GPU_IDS=0 bash run_scaling_infinity.sh
#   FAMILY=softthresh GAMMA=0.5 GPU_IDS=1 bash run_scaling_infinity.sh
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

GPU_IDS="${GPU_IDS:-0}"
FAMILY="${FAMILY:?softand|softthresh}"
GAMMA="${GAMMA:?0.5|2}"
# Large-N: keep 1 worker/GPU to avoid host/VRAM spikes; pack across GPUs instead.
WORKERS="${WORKERS:-1}"

# Locked schedule ≈ median 400k SoftAND/ST winners (param_lr≈1.2e-3, epochs≈21, decay≈0.96)
LR=0.0012
EPOCHS=21
DECAY=0.96

case "$FAMILY" in
  softand)
    RK=softand
    RS='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
    TAG="scale_inf_softand_g${GAMMA}"
    SIZES=(800000 1600000 3200000)
    ;;
  softthresh|st15)
    RK=softthresh
    RS='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
    TAG="scale_inf_st15_g${GAMMA}"
    SIZES=(3200000)
    ;;
  *) echo "FAMILY must be softand or softthresh"; exit 1 ;;
esac

LOG=$LOGDIR/scaling_${TAG}.log
STATUS=$LOGDIR/scaling_${TAG}.status
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304 305 306 307 308 309)

: > "$LOG"
echo "running=${TAG} started=$(date -Iseconds) gpu=$GPU_IDS workers=$WORKERS n_trials=1 locked_lr=$LR epochs=$EPOCHS" > "$STATUS"
echo "===== INFINITY ${TAG} $(date -Iseconds) sizes=${SIZES[*]} =====" | tee -a "$LOG"
set +e
docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
  -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
  -v /home/roee/git-repos/OPC:/app -w /app \
  opc:gpu -m training.run_full_study_parallel \
  --datasets ml --train-sizes "${SIZES[@]}" --val-size 20000 \
  --shared-regression-size 50000 --nested-train-prefixes \
  --reward-data train --crossfit-folds 5 \
  --n-trials 1 \
  --lr-range "$LR" "$LR" \
  --epochs-range "$EPOCHS" "$EPOCHS" \
  --lr-decay-range "$DECAY" "$DECAY" \
  --policy-losses dr --opc-gradient direct \
  --train-weights none --select-weights clip:10 --learn-logit-scale \
  --sampler random --skip-completed --slim --require-cuda \
  --stage development --emb-dir BPR/embeddings --out-dir artifacts/full_study \
  --methods nll opc hybrid_seq_f0.5 --seeds "${SEEDS[@]}" \
  --num-gpus 1 --max-workers "$WORKERS" --min-workers 1 \
  --policy-transform linear --bias-configs high \
  --residual-kind "$RK" --residual-spec "$RS" --residual-gamma "$GAMMA" \
  --run-tag "$TAG" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "===== INFINITY END ${TAG} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=$rc" > "$STATUS"
exit "$rc"
