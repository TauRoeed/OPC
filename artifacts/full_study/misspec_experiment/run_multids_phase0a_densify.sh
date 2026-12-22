#!/bin/bash
# Densify γ grid for near-miss multi-ds catalogs (G2/G4 sandwich).
# kuairec: need γ in (0.25, 0.5) — G2 fails at 0.25, G4 at 0.5.
# kuairand/anime: need γ in (0.5, 1.0) — G2 fails at 0.5 (barely), G4 at 1.0.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
OUT_ROOT=$ROOT/phase0a_multids
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
THREADS_PER_JOB="${THREADS_PER_JOB:-10}"

run_ds() {
  local ds="$1"; shift
  local gpu="$1"; shift
  local gammas=("$@")
  local out="$OUT_ROOT/$ds"
  local log="$LOGDIR/phase0a_multids_${ds}_densify.log"
  mkdir -p "$out"
  {
    echo "===== PHASE0a DENSIFY $ds GPU=$gpu gammas=${gammas[*]} $(date -Iseconds) ====="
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
    --gammas 0 "${gammas[@]}" \
    --kinds rstar nc1 \
    --residual-spec s=1,m=4,psi=tanh \
    --emb-dir BPR/embeddings \
    --ctr 0.05 \
    --out "$out" \
    2>&1 | tee -a "$log"
  echo "===== DONE densify $ds $(date -Iseconds) =====" | tee -a "$log"
}

# Resume-safe: existing γ cells skipped via done-set in misspec_phase0a.
run_ds kuairec 0 0.35 0.4 &
pid1=$!
run_ds kuairand 1 0.6 0.75 &
pid2=$!
run_ds anime 3 0.6 0.75 &
pid3=$!

rc=0
wait $pid1 || rc=1
wait $pid2 || rc=1
wait $pid3 || rc=1

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT" \
  2>&1 | tee -a "$LOGDIR/phase0a_multids_densify_merge.log"

echo "===== DENSIFY ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
