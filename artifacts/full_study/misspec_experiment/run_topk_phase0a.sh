#!/bin/bash
# Top-K candidate Phase-0a (PROTOCOL_DRAFT_topk_candidates.md).
# One (dataset, K) per GPU container to avoid CUDA capture races.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/phase0a_topk.nohup
mkdir -p "$ROOT/logs" "$ROOT/phase0a_topk"

run_one() {
  local ds="$1" k="$2" gpu="$3"
  local out="$ROOT/phase0a_topk/k${k}/${ds}"
  mkdir -p "$out"
  echo "===== TOPK k=$k ds=$ds gpu=$gpu $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus "device=$gpu" --shm-size=32g \
    -e CUDA_LAUNCH_BLOCKING=1 \
    -e OMP_NUM_THREADS=10 -e MKL_NUM_THREADS=10 -e OPENBLAS_NUM_THREADS=10 -e TORCH_NUM_THREADS=10 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.misspec_phase0a \
    --datasets "$ds" \
    --seeds 200 201 202 \
    --bias-configs high \
    --gammas 0 0.25 0.5 0.6 1.0 \
    --kinds rstar nc1 \
    --residual-spec s=1,m=4,psi=tanh \
    --candidate-topk "$k" \
    --emb-dir BPR/embeddings \
    --ctr 0.05 \
    --out "$out" \
    2>&1 | tee -a "$LOG"
  echo "===== END k=$k ds=$ds rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

# Wave 1: K=1766 on 4 datasets
run_one ml 1766 0 &
run_one anime 1766 1 &
run_one kuairand 1766 2 &
run_one kuairec 1766 3 &
wait

# Wave 2: K=500
run_one ml 500 0 &
run_one anime 500 1 &
run_one kuairand 500 2 &
run_one kuairec 500 3 &
wait

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_topk_probe.py \
  2>&1 | tee -a "$ROOT/logs/phase0a_topk_compare.txt"

echo "===== TOPK PHASE0a ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
