#!/bin/bash
# Cookbook LOCK transfer: anime@mlsize — well-spec (γ=0 bias=none) + SoftAND γ=2 bias=high.
# Embeddings: BPR/embeddings_mlsize (same catalog size as ML; phase0a transfer convention).
# Wall-time (4× GPU, n_trials=20, 10 seeds): ~8–15 min/tag × 3 tags ≈ 30–45 min.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/cookbook_anime_lock.log

GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -ra _GARR <<< "$GPU_IDS"
NGPU=${#_GARR[@]}
NWORK="${NWORK:-$NGPU}"

SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
F_SEEDS=(320 321 322 323 324 325 326 327 328 329)
N_SEEDS=(300 301 302 303 304 305 306 307 308 309)

COMMON=(
  --datasets anime
  --emb-dir BPR/embeddings_mlsize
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
  --skip-completed
  --slim
  --require-cuda
  --stage confirmatory
  --out-dir artifacts/full_study
  --methods nll opc dm
  --num-gpus "$NGPU"
  --max-workers "$NWORK"
  --min-workers 1
)

run_tag() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=64g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --run-tag "$tag" "$@" 2>&1 | tee -a "$LOG"
  echo "===== END $tag rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

{
  echo "===== COOKBOOK ANIME LOCK $(date -Iseconds) GPUs=$GPU_IDS ====="

  # Well-spec linear (W0 analog)
  run_tag cookbook_anime_g0_none_lin \
    --seeds "${F_SEEDS[@]}" \
    --bias-configs none \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 0 \
    --policy-transform linear

  # Well-spec mlp64
  run_tag cookbook_anime_g0_none_mlp64 \
    --seeds "${F_SEEDS[@]}" \
    --bias-configs none \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 0 \
    --policy-transform linear+mlp \
    --mlp-hidden 64

  # SoftAND γ=2 high linear (SA_capflip analog)
  run_tag cookbook_anime_softand_g2_high_lin \
    --seeds "${N_SEEDS[@]}" \
    --bias-configs high \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 2 \
    --policy-transform linear

  # SoftAND γ=2 high mlp64
  run_tag cookbook_anime_softand_g2_high_mlp64 \
    --seeds "${N_SEEDS[@]}" \
    --bias-configs high \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 2 \
    --policy-transform linear+mlp \
    --mlp-hidden 64

  echo "===== COOKBOOK ANIME HPO DONE $(date -Iseconds) ====="
} 2>&1 | tee -a "$LOG"
