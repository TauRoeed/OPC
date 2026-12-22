#!/bin/bash
# Phase-1 NC1 negative control DiD: same arms as Phase 1, residual-kind=nc1 at γ*.
# Reuses Phase-1 γ=0 (kind is none at γ=0) for the baseline D(0).
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/phase1_nc1_did.log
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
  --num-gpus 4
  --max-workers 2
  --min-workers 1
  --skip-completed
  --stage confirmatory
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --residual-kind nc1
  --residual-spec s=1,m=4,psi=tanh
)

echo "===== START nlres_p1_nc1_g0.5 $(date -Iseconds) =====" | tee -a "$LOG"
docker run --rm --gpus all --shm-size=128g \
  -v /home/roee/git-repos/OPC:/app -w /app \
  opc:gpu -m training.run_full_study_parallel \
  "${COMMON[@]}" --residual-gamma 0.5 --run-tag nlres_p1_nc1_g0.5 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "===== END nlres_p1_nc1_g0.5 rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
exit $rc
