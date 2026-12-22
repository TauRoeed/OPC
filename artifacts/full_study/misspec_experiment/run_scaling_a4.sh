#!/bin/bash
# Scaling P0-A4: HPO 20 vs 60 via one 60-trial run (best-of-first-20 from trials log).
# N∈{25k,400k}, R* γ=2, methods {nll,opc}, seeds 100-102. GPU2 only.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_a4.log
STATUS=$LOGDIR/scaling_a4.status

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU2 busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

GPU_IDS="${GPU_IDS:-2}"
RSTAR_SPEC='s=1,m=4,psi=tanh'

{
  echo "===== SCALING A4 $(date -Iseconds) ====="
  echo "GPU_IDS=$GPU_IDS n_trials=60 (analyze first-20 vs all-60)"
} | tee -a "$LOG"
echo "running=scale_a4_rstar_g2 started=$(date -Iseconds)" > "$STATUS"

set +e
docker run --rm --gpus "device=${GPU_IDS}" --shm-size=64g \
  -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
  -v /home/roee/git-repos/OPC:/app -w /app \
  opc:gpu -m training.run_full_study_parallel \
  --datasets ml \
  --train-sizes 25000 400000 \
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
  --bias-configs high \
  --skip-completed \
  --slim \
  --require-cuda \
  --stage development \
  --emb-dir BPR/embeddings \
  --out-dir artifacts/full_study \
  --methods nll opc \
  --seeds 100 101 102 \
  --num-gpus 1 \
  --max-workers 1 \
  --min-workers 1 \
  --policy-transform linear \
  --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 2 \
  --run-tag scale_a4_rstar_g2 \
  2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "===== SCALING A4 END rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
echo "done=$(date -Iseconds) rc=$rc" > "$STATUS"
exit "$rc"
