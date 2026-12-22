#!/bin/bash
# Multi-dataset Phase-0a — one docker job per dataset / GPU (resume-safe).
# Tractable catalogs only. Anime included for OPC/NLL scope, not CausE.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
OUT_ROOT=$ROOT/phase0a_multids
LOGDIR=$ROOT/logs
mkdir -p "$OUT_ROOT" "$LOGDIR"

# Override with DATASETS="kuairec myket" etc. Anime alone is safest (≈800M pairs).
DATASETS=(${DATASETS:-kuairec kuairand myket anime})
# Cap BLAS/torch threads so N jobs don't thrash the 48-CPU host.
THREADS_PER_JOB="${THREADS_PER_JOB:-8}"

COMMON=(
  -m training.misspec_phase0a
  --seeds 200 201 202
  --bias-configs high
  --gammas 0 0.25 0.5 1.0
  --kinds rstar nc1
  --residual-spec s=1,m=4,psi=tanh
  --emb-dir BPR/embeddings
  --ctr 0.05
)

PIDS=()
for i in "${!DATASETS[@]}"; do
  ds="${DATASETS[$i]}"
  gpu=$((i % 4))
  out="$OUT_ROOT/$ds"
  log="$LOGDIR/phase0a_multids_${ds}.log"
  mkdir -p "$out"
  {
    echo "===== PHASE0a MULTI-DS $ds GPU=$gpu threads=$THREADS_PER_JOB $(date -Iseconds) ====="
  } | tee -a "$log"
  docker run --rm --gpus "device=$gpu" --shm-size=32g \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e OMP_NUM_THREADS="$THREADS_PER_JOB" \
    -e MKL_NUM_THREADS="$THREADS_PER_JOB" \
    -e OPENBLAS_NUM_THREADS="$THREADS_PER_JOB" \
    -e NUMEXPR_NUM_THREADS="$THREADS_PER_JOB" \
    -e TORCH_NUM_THREADS="$THREADS_PER_JOB" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu "${COMMON[@]}" --datasets "$ds" --out "$out" \
    2>&1 | tee -a "$log" &
  PIDS+=($!)
  echo "launched $ds pid=${PIDS[-1]} gpu=$gpu"
done

rc=0
for i in "${!PIDS[@]}"; do
  pid=${PIDS[$i]}
  ds=${DATASETS[$i]}
  if wait "$pid"; then
    echo "===== DONE $ds $(date -Iseconds) =====" | tee -a "$LOGDIR/phase0a_multids_${ds}.log"
  else
    echo "===== FAIL $ds rc=$? $(date -Iseconds) =====" | tee -a "$LOGDIR/phase0a_multids_${ds}.log"
    rc=1
  fi
done

# Merge CSVs + per-dataset gates
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT" \
  2>&1 | tee -a "$LOGDIR/phase0a_multids_merge.log"

echo "===== PHASE0a MULTI-DS PARALLEL ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
