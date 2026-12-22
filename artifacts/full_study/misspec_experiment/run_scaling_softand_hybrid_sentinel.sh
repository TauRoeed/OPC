#!/bin/bash
# Priority 4 — SoftAND hybrid densify at sentinel N∈{6.25k,25k,100k}.
# Methods: nll, opc, hybrid_seq_f0.25/0.5/0.75/adapt. γ∈{0,0.5,2}. Seeds 300–309.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_softand_hybrid_sentinel.log
STATUS=$LOGDIR/scaling_softand_hybrid_sentinel.status

GPU_IDS="${GPU_IDS:-3}"
WORKERS="${WORKERS:-2}"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304 305 306 307 308 309)
SIZES=(6250 25000 100000)
METHODS=(nll opc hybrid_seq_f0.25 hybrid_seq_f0.5 hybrid_seq_f0.75 hybrid_seq_adapt)
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
GAMMAS=(0 0.5 2)

run_one() {
  local g="$1"
  local tag="scale_sm_softand_hyb_g${g}"
  echo "===== SOFTAND HYB ${tag} $(date -Iseconds) =====" | tee -a "$LOG"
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
    --methods "${METHODS[@]}" --seeds "${SEEDS[@]}" \
    --num-gpus 1 --max-workers "$WORKERS" --min-workers 1 \
    --policy-transform linear --bias-configs high \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma "$g" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== SOFTAND HYB END ${tag} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

: > "$LOG"
echo "===== SOFTAND HYBRID SENTINEL START $(date -Iseconds) =====" | tee -a "$LOG"
for g in "${GAMMAS[@]}"; do
  run_one "$g" || true
done
echo "===== SOFTAND HYBRID SENTINEL DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds)" > "$STATUS"
