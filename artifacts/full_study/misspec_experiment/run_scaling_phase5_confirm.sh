#!/bin/bash
# Scaling Phase 5 confirmatory — seeds 400–419, R* γ∈{0.5,2}, N_max=400k densified.
# linear; nll/opc/hybrid; n_trials=60. GPU_IDS default 0 (override when free).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_phase5.log
STATUS=$LOGDIR/scaling_phase5.status

GPU_IDS="${GPU_IDS:-0}"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=($(seq 400 419))
SIZES=(6250 12500 25000 50000 100000 200000 400000)
METHODS=(nll opc hybrid_seq_f0.5)
RSTAR_SPEC='s=1,m=4,psi=tanh'
GAMMAS=(2 0.5)

COMMON=(
  --datasets ml --train-sizes "${SIZES[@]}" --val-size 20000
  --shared-regression-size 50000 --nested-train-prefixes
  --reward-data train --crossfit-folds 5 --n-trials 60
  --lr-range 1e-4 2e-3 --epochs-range 5 30
  --policy-losses dr --opc-gradient direct
  --train-weights none --select-weights clip:10 --learn-logit-scale
  --sampler random --skip-completed --slim --require-cuda
  --stage confirmatory --emb-dir BPR/embeddings --out-dir artifacts/full_study
  --methods "${METHODS[@]}" --seeds "${SEEDS[@]}"
  --num-gpus 1 --max-workers 1 --min-workers 1
  --policy-transform linear --bias-configs high
)

run_world() {
  local tag="$1"; shift
  echo "===== PHASE5 ${tag} $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=${tag} started=$(date -Iseconds) gpu=$GPU_IDS" > "$STATUS"
  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== PHASE5 END ${tag} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

echo "===== SCALING PHASE5 START $(date -Iseconds) =====" | tee "$LOG"
for g in "${GAMMAS[@]}"; do
  run_world "scale_p5_rstar_g${g}" \
    --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma "$g" || true
done
echo "===== SCALING PHASE5 DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=0" > "$STATUS"
