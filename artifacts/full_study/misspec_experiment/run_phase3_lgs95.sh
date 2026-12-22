#!/bin/bash
# Phase-3 threat: sharper logger (greedy_share=0.95). Same identifying linear DiD as Phase 1.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/phase3_lgs95.log
mkdir -p artifacts/full_study/misspec_experiment/logs

COMMON=(
  --datasets ml
  --seeds 300 301 302 303 304 305 306 307 308 309
  --train-sizes 100000
  --val-size 20000
  --n-trials 20
  --policy-losses dr
  --opc-gradient direct
  --train-weights none
  --select-weights clip:10
  --learn-logit-scale
  --sampler random
  --lr-range 1e-4 2e-3
  --epochs-range 5 30
  --bias-configs high
  --methods opc nll nll_dr dm
  --policy-transform linear
  --logger-greedy-share 0.95
  --num-gpus 4
  --max-workers 2
  --min-workers 1
  --skip-completed
  --stage confirmatory
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --residual-kind rstar
  --residual-spec s=1,m=4,psi=tanh
)

run_g() {
  local g="$1"
  local tag="nlres_p3_lgs95_rstar_g${g}"
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --residual-gamma "$g" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

run_g 0
run_g 0.5

echo "===== PHASE3 ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
