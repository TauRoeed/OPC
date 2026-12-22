#!/bin/bash
# Scaling Phase 3 — sparse N×C surface (policy capacity).
# Worlds: R* γ=2, SoftThresh γ=2, R* γ=0; C∈{mlp64,mlp256,mlp1024}; N∈{25k,100k,400k}.
# Seeds 300–309; methods nll+opc (no hybrid — capacity×N style). GPU_IDS default 3.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_phase3.log
STATUS=$LOGDIR/scaling_phase3.status

GPU_IDS="${GPU_IDS:-3}"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304 305 306 307 308 309)
SIZES=(25000 100000 400000)
METHODS=(nll opc)
HS=(64 256 1024)
RSTAR_SPEC='s=1,m=4,psi=tanh'
ST_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'

run_cell() {
  local tag="$1"; shift
  local H="$1"; shift
  {
    echo "===== PHASE3 tag=${tag} H=${H} $(date -Iseconds) ====="
  } | tee -a "$LOG"
  echo "running=${tag} started=$(date -Iseconds) gpu=$GPU_IDS" > "$STATUS"
  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    --datasets ml \
    --train-sizes "${SIZES[@]}" \
    --val-size 20000 \
    --shared-regression-size 50000 \
    --nested-train-prefixes \
    --reward-data train --crossfit-folds 5 \
    --n-trials 60 \
    --lr-range 1e-4 2e-3 \
    --epochs-range 5 30 \
    --policy-losses dr \
    --opc-gradient direct \
    --train-weights none \
    --select-weights clip:10 \
    --learn-logit-scale \
    --sampler random \
    --skip-completed --slim --require-cuda \
    --stage development \
    --emb-dir BPR/embeddings \
    --out-dir artifacts/full_study \
    --methods "${METHODS[@]}" \
    --seeds "${SEEDS[@]}" \
    --num-gpus 1 --max-workers 1 --min-workers 1 \
    --policy-transform linear+mlp --mlp-hidden "$H" \
    --bias-configs high \
    "$@" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== PHASE3 END tag=${tag} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

{
  echo "===== SCALING PHASE3 START $(date -Iseconds) ====="
  echo "H∈{${HS[*]}} N∈{${SIZES[*]}} seeds=${SEEDS[*]} GPU=$GPU_IDS"
} | tee "$LOG"

# Order: strong misspec first, then mild γ=0 capacity check
for H in "${HS[@]}"; do
  run_cell "scale_p3_rstar_g2_mlp${H}" "$H" \
    --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 2 \
    || true
  run_cell "scale_p3_st15_g2_mlp${H}" "$H" \
    --residual-kind softthresh --residual-spec "$ST_SPEC" --residual-gamma 2 \
    || true
  run_cell "scale_p3_rstar_g0_mlp${H}" "$H" \
    --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0 \
    || true
done

echo "===== SCALING PHASE3 ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=0" > "$STATUS"
