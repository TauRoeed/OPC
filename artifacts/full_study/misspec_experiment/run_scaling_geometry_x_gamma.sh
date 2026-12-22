#!/bin/bash
# Priority 2 — matched group/vector @ kept=0.50 × SoftThresh γ∈{0,2}, small N.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_geometry_x_gamma.log
STATUS=$LOGDIR/scaling_geometry_x_gamma.status

GPU_IDS="${GPU_IDS:-2}"
WORKERS="${WORKERS:-2}"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304 305 306 307 308 309)
SIZES=(6250 12500 25000)
METHODS=(nll opc hybrid_seq_f0.5)
ST_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
GAMMAS=(0 2)
# label|bias
AXES=(
  "group50|none/high/none"
  "vector50|none/none/high"
)
BKT=0.5

run_one() {
  local label="$1" bias="$2" g="$3"
  local tag="scale_geom_st15_${label}_g${g}"
  echo "===== GEOM ${tag} $(date -Iseconds) =====" | tee -a "$LOG"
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
    --policy-transform linear --bias-configs "$bias" --bias-kept-target "$BKT" \
    --residual-kind softthresh --residual-spec "$ST_SPEC" --residual-gamma "$g" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== GEOM END ${tag} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

: > "$LOG"
echo "===== GEOMETRY x GAMMA START $(date -Iseconds) =====" | tee -a "$LOG"
for ax in "${AXES[@]}"; do
  IFS='|' read -r label bias <<<"$ax"
  for g in "${GAMMAS[@]}"; do
    run_one "$label" "$bias" "$g" || true
  done
done
echo "===== GEOMETRY x GAMMA DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds)" > "$STATUS"
