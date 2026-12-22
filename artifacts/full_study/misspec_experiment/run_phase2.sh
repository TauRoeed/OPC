#!/bin/bash
# Phase-2: OPC-mlp64 vs CausE-cap-mlp64 + linear CausE-cap / BLOB-l10-nq refs.
# Locked residual world (rstar, γ∈{0,0.25,0.5}, ml, seeds 300-309, raw DR).
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/phase2.log
mkdir -p artifacts/full_study/misspec_experiment/logs

BASE=(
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
  --cause-family cap
  --cause-rhos 0
  --cause-lr-range 3e-4 3e-2
  --cause-epochs 30 100 300
  --cause-l2 0 1e-5 1e-3
  --cause-cf 0 1 10
  --cause-tie symmetric
  --cause-bias-inits base_rate
)

run_g() {
  local g="$1"
  local tier="$2"
  shift 2
  local tag="nlres_p2_rstar_g${g}_${tier}"
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${BASE[@]}" --residual-gamma "$g" --run-tag "$tag" "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

for g in 0 0.5 0.25; do
  # matched mlp64: OPC + CausE-cap on the same transform
  run_g "$g" mlp64 \
    --methods opc cause \
    --policy-transform linear+mlp \
    --mlp-hidden 64
  # frozen linear refs: CausE-cap-affine + BLOB-l10-nq
  run_g "$g" refs \
    --methods cause blob \
    --policy-transform linear \
    --blob-families nq \
    --blob-variants L10 \
    --blob-lr-range 3e-3 3e-1 \
    --blob-epochs 10 30 100 300 1000 \
    --blob-wa-m -1 1 3 \
    --blob-wb-m -6 -3 0 \
    --blob-kappa-s 0.1
done

echo "===== PHASE2 ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
