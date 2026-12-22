#!/bin/bash
# C3 catalog-amp Phase-0a (PROTOCOL_DRAFT_catalog_amp.md). Primary mode: sqrt_na.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
MODE="${1:-sqrt_na}"
OUT_ROOT=$ROOT/phase0a_catalog_amp/$MODE
LOGDIR=$ROOT/logs
mkdir -p "$OUT_ROOT" "$LOGDIR"
THREADS_PER_JOB="${THREADS_PER_JOB:-10}"

DATASETS=(ml anime kuairand kuairec)
PIDS=()
for i in "${!DATASETS[@]}"; do
  ds="${DATASETS[$i]}"
  gpu=$((i % 4))
  out="$OUT_ROOT/$ds"
  log="$LOGDIR/phase0a_camp_${MODE}_${ds}.log"
  mkdir -p "$out"
  {
    echo "===== CATALOG_AMP mode=$MODE $ds GPU=$gpu $(date -Iseconds) ====="
  } | tee -a "$log"
  docker run --rm --gpus "device=$gpu" --shm-size=32g \
    -e CUDA_VISIBLE_DEVICES=0 \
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
    --catalog-amp-mode "$MODE" \
    --emb-dir BPR/embeddings \
    --ctr 0.05 \
    --out "$out" \
    2>&1 | tee -a "$log" &
  PIDS+=($!)
  echo "launched $ds pid=${PIDS[-1]} gpu=$gpu mode=$MODE"
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=1
done

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT" \
  2>&1 | tee "$LOGDIR/phase0a_camp_${MODE}_gates.txt"

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_catalog_amp.py \
  --mode "$MODE" \
  2>&1 | tee -a "$LOGDIR/phase0a_camp_${MODE}_compare.txt"

echo "===== CATALOG_AMP mode=$MODE ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
