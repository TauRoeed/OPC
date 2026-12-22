#!/bin/bash
# Competitive-mass densify Phase-0a on CPU (PROTOCOL_DRAFT_competitive_mass.md).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
EMB_ROOT=BPR/embeddings_dense
mkdir -p "$LOGDIR"
THREADS="${THREADS_PER_JOB:-12}"

echo "===== prepare dense embeddings $(date -Iseconds) =====" | tee -a "$LOGDIR/phase0a_dense_cpu.nohup"
docker run --rm -e CUDA_VISIBLE_DEVICES= -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/prepare_dense_embeddings.py \
  --src BPR/embeddings --dst-root "$EMB_ROOT" \
  --datasets ml anime kuairand kuairec \
  --variants dense_mlsize head650 \
  2>&1 | tee -a "$LOGDIR/phase0a_dense_cpu.nohup"

# Prefer anime+ml first (decision); pass DATASETS="ml anime" to skip kuai.
VARIANTS=(dense_mlsize head650)
# shellcheck disable=SC2206
DATASETS=(${DATASETS:-ml anime kuairand kuairec})
PIDS=()
for variant in "${VARIANTS[@]}"; do
  for ds in "${DATASETS[@]}"; do
    out="$ROOT/phase0a_dense/${variant}/${ds}"
    log="$LOGDIR/phase0a_dense_${variant}_${ds}_cpu.log"
    mkdir -p "$out"
    echo "===== DENSE $variant $ds CPU $(date -Iseconds) =====" | tee -a "$log"
    docker run --rm --shm-size=16g \
      -e CUDA_VISIBLE_DEVICES= \
      -e OMP_NUM_THREADS="$THREADS" -e MKL_NUM_THREADS="$THREADS" \
      -e OPENBLAS_NUM_THREADS="$THREADS" -e TORCH_NUM_THREADS="$THREADS" \
      -v /home/roee/git-repos/OPC:/app -w /app \
      opc:gpu -m training.misspec_phase0a \
      --datasets "$ds" \
      --seeds 200 201 202 \
      --bias-configs high \
      --gammas 0 0.25 0.5 0.6 1.0 \
      --kinds rstar nc1 \
      --residual-spec s=1,m=4,psi=tanh \
      --emb-dir "$EMB_ROOT/$variant" \
      --ctr 0.05 \
      --out "$out" \
      2>&1 | tee -a "$log" &
    PIDS+=($!)
    echo "launched $variant/$ds pid=${PIDS[-1]}"
  done
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=1
done

for variant in "${VARIANTS[@]}"; do
  docker run --rm -e CUDA_VISIBLE_DEVICES= -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
    artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
    --root "$ROOT/phase0a_dense/$variant" \
    --out "$ROOT/phase0a_dense/$variant" \
    2>&1 | tee "$LOGDIR/phase0a_dense_${variant}_gates.txt"
done

docker run --rm -e CUDA_VISIBLE_DEVICES= -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_dense_probe.py \
  2>&1 | tee "$LOGDIR/phase0a_dense_compare.txt"

echo "===== DENSE PHASE0a CPU ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
