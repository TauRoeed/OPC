#!/bin/bash
# ML-sized subsample Phase-0a (PROTOCOL_DRAFT_mlsize_subsample.md).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
OUT_ROOT=$ROOT/phase0a_mlsize
LOGDIR=$ROOT/logs
EMB=BPR/embeddings_mlsize
mkdir -p "$OUT_ROOT" "$LOGDIR"
THREADS_PER_JOB="${THREADS_PER_JOB:-10}"

echo "===== prepare embeddings $(date -Iseconds) =====" | tee -a "$LOGDIR/phase0a_mlsize.nohup"
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/prepare_mlsize_embeddings.py \
  --src BPR/embeddings --dst "$EMB" \
  --datasets ml anime myket kuairand kuairec \
  2>&1 | tee -a "$LOGDIR/phase0a_mlsize.nohup"

DATASETS=(ml anime myket kuairand kuairec)
PIDS=()
for i in "${!DATASETS[@]}"; do
  ds="${DATASETS[$i]}"
  gpu=$((i % 4))
  out="$OUT_ROOT/$ds"
  log="$LOGDIR/phase0a_mlsize_${ds}.log"
  mkdir -p "$out"
  {
    echo "===== MLSIZE PHASE0a $ds GPU=$gpu $(date -Iseconds) ====="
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
    --emb-dir "$EMB" \
    --ctr 0.05 \
    --out "$out" \
    2>&1 | tee -a "$log" &
  PIDS+=($!)
  echo "launched $ds pid=${PIDS[-1]} gpu=$gpu"
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=1
done

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT" \
  2>&1 | tee "$LOGDIR/phase0a_mlsize_gates.txt"

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_mlsize_vs_full.py \
  2>&1 | tee -a "$LOGDIR/phase0a_mlsize_compare.txt"

echo "===== MLSIZE PHASE0a ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
