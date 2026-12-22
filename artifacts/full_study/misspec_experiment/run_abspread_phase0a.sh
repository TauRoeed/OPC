#!/bin/bash
# Absolute-spread Phase-0a probe (PROTOCOL_DRAFT_absolute_spread.md §2).
# K_eff = 0.5 * nA_ml = 1766.5 → logging_spread = K_eff / nA.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
OUT_ROOT=$ROOT/phase0a_abspread
LOGDIR=$ROOT/logs
mkdir -p "$OUT_ROOT" "$LOGDIR"
THREADS_PER_JOB="${THREADS_PER_JOB:-10}"
KEFF=1766.5

# nA from embeddings: kuairec=10611, kuairand=7579
declare -A SPREAD=(
  [kuairec]=0.166478
  [kuairand]=0.233079
)
declare -A GPU=(
  [kuairec]=2
  [kuairand]=3
)

COMMON=(
  -m training.misspec_phase0a
  --seeds 200 201 202
  --bias-configs high
  --gammas 0 0.25 0.5 0.6 1.0
  --kinds rstar nc1
  --residual-spec s=1,m=4,psi=tanh
  --emb-dir BPR/embeddings
  --ctr 0.05
  --best-ctr 0.30
  --logger-greedy-share 0.8
)

PIDS=()
for ds in kuairec kuairand; do
  gpu=${GPU[$ds]}
  spread=${SPREAD[$ds]}
  out="$OUT_ROOT/$ds"
  log="$LOGDIR/phase0a_abspread_${ds}.log"
  mkdir -p "$out"
  {
    echo "===== ABSPREAD PHASE0a $ds spread=$spread K_eff=$KEFF GPU=$gpu $(date -Iseconds) ====="
  } | tee -a "$log"
  docker run --rm --gpus "device=$gpu" --shm-size=32g \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e OMP_NUM_THREADS="$THREADS_PER_JOB" \
    -e MKL_NUM_THREADS="$THREADS_PER_JOB" \
    -e OPENBLAS_NUM_THREADS="$THREADS_PER_JOB" \
    -e NUMEXPR_NUM_THREADS="$THREADS_PER_JOB" \
    -e TORCH_NUM_THREADS="$THREADS_PER_JOB" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu "${COMMON[@]}" \
    --datasets "$ds" \
    --logging-spread "$spread" \
    --out "$out" \
    2>&1 | tee -a "$log" &
  PIDS+=($!)
  echo "launched $ds pid=${PIDS[-1]} gpu=$gpu spread=$spread"
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=1
done

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT" \
  2>&1 | tee "$LOGDIR/phase0a_abspread_gates.txt"

echo "===== ABSPREAD PHASE0a ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
