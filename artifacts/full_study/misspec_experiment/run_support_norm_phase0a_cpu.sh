#!/bin/bash
# C2 support-norm Phase-0a on CPU (no GPUs).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
K="${1:-1766}"
OUT_ROOT=$ROOT/phase0a_support_norm/k${K}
LOGDIR=$ROOT/logs
mkdir -p "$OUT_ROOT" "$LOGDIR"
# 48 cores: 4 jobs × 10 threads leaves headroom
THREADS_PER_JOB="${THREADS_PER_JOB:-10}"

DATASETS=(ml anime kuairand kuairec)
PIDS=()
for ds in "${DATASETS[@]}"; do
  out="$OUT_ROOT/$ds"
  log="$LOGDIR/phase0a_support_k${K}_${ds}_cpu.log"
  mkdir -p "$out"
  {
    echo "===== SUPPORT_NORM CPU k=$K $ds $(date -Iseconds) ====="
  } | tee -a "$log"
  docker run --rm --shm-size=32g \
    -e CUDA_VISIBLE_DEVICES= \
    -e OMP_NUM_THREADS="$THREADS_PER_JOB" \
    -e MKL_NUM_THREADS="$THREADS_PER_JOB" \
    -e OPENBLAS_NUM_THREADS="$THREADS_PER_JOB" \
    -e NUMEXPR_NUM_THREADS="$THREADS_PER_JOB" \
    -e TORCH_NUM_THREADS="$THREADS_PER_JOB" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.misspec_phase0a \
    --datasets "$ds" \
    --seeds 200 201 202 \
    --bias-configs high \
    --gammas 0 0.25 0.5 0.6 1.0 \
    --kinds rstar nc1 \
    --residual-spec s=1,m=4,psi=tanh \
    --phi-norm support_topk \
    --support-k "$K" \
    --emb-dir BPR/embeddings \
    --ctr 0.05 \
    --out "$out" \
    2>&1 | tee -a "$log" &
  PIDS+=($!)
  echo "launched CPU $ds pid=${PIDS[-1]}"
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=1
done

docker run --rm -e CUDA_VISIBLE_DEVICES= -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT" \
  2>&1 | tee "$LOGDIR/phase0a_support_k${K}_gates_cpu.txt"

docker run --rm -e CUDA_VISIBLE_DEVICES= -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_support_norm.py \
  --k "$K" \
  2>&1 | tee -a "$LOGDIR/phase0a_support_k${K}_compare_cpu.txt"

echo "===== SUPPORT_NORM CPU k=$K ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
