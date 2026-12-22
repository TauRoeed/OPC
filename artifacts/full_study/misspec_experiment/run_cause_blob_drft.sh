#!/bin/bash
# CausE-cap + BLOB-L10 sequential raw-DR fine-tune (PROTOCOL_DRAFT_cause_blob_drft.md).
# One docker per (gamma, seed) on a dedicated GPU — avoids multi-proc CUDA capture races.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/cause_blob_drft.log
mkdir -p artifacts/full_study/misspec_experiment/logs

COMMON=(
  --datasets ml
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
  --num-gpus 1
  --max-workers 1
  --min-workers 1
  --skip-completed
  --stage confirmatory
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --residual-kind rstar
  --residual-spec s=1,m=4,psi=tanh
  --methods cause blob
  --policy-transform linear
  --cause-family cap
  --cause-rhos 0
  --cause-lr-range 3e-4 3e-2
  --cause-epochs 30 100 300
  --cause-l2 0 1e-5 1e-3
  --cause-cf 0 1 10
  --cause-tie symmetric
  --cause-bias-inits base_rate
  --cause-dr-finetune
  --cause-dr-finetune-frac 0.5
  --blob-families nq
  --blob-variants L10
  --blob-lr-range 3e-3 3e-1
  --blob-epochs 10 30 100 300 1000
  --blob-wa-m -1 1 3
  --blob-wb-m -6 -3 0
  --blob-kappa-s 0.1
  --blob-dr-finetune
  --blob-dr-finetune-frac 0.5
)

SEEDS=(300 301 302 303 304)
run_one() {
  local g="$1" seed="$2" gpu="$3"
  local tag="nlres_p2b_drft_rstar_g${g}"
  echo "===== START $tag seed=$seed gpu=$gpu $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus "device=$gpu" --shm-size=32g \
    -e CUDA_LAUNCH_BLOCKING=1 \
    -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e TORCH_NUM_THREADS=8 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --residual-gamma "$g" --run-tag "$tag" --seeds "$seed" \
    2>&1 | tee -a "$LOG"
  echo "===== END $tag seed=$seed rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

for g in 0 0.5; do
  # wave of 4 GPUs, then leftover seed on GPU 0
  for i in 0 1 2 3; do
    run_one "$g" "${SEEDS[$i]}" "$i" &
  done
  wait
  run_one "$g" "${SEEDS[4]}" 0
done

echo "===== CAUSE/BLOB DRFT ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
