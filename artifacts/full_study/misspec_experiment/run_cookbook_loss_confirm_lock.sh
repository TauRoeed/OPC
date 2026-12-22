#!/bin/bash
# Fair OPC-loss confirmatory HPO on ML SoftAND-capflip + W0.
# Same budget as cookbook locks: n_trials=20, epochs 5–30, lr 1e-4–2e-3, 10 seeds.
# Losses: sndr (batch SN) and ipw — vs locked dr baseline (existing tags).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/cookbook_loss_confirm_lock.log
mkdir -p "$ROOT/logs"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -ra _GARR <<< "$GPU_IDS"
NGPU=${#_GARR[@]}
NWORK="${NWORK:-$NGPU}"

SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
F_SEEDS=(320 321 322 323 324 325 326 327 328 329)
N_SEEDS=(300 301 302 303 304 305 306 307 308 309)

COMMON=(
  --datasets ml
  --emb-dir BPR/embeddings
  --train-sizes 100000
  --val-size 20000
  --n-trials 20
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

run_loss_pair() {
  local loss="$1"
  local sn_extra=()
  if [[ "$loss" == "sndr" ]]; then
    sn_extra=(--sn-scope batch)
  fi
  # W0 linear + mlp
  run_tag "cookbook_loss_${loss}_g0_none_lin" \
    --policy-losses "$loss" "${sn_extra[@]}" \
    --seeds "${F_SEEDS[@]}" --bias-configs none \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 0 \
    --policy-transform linear
  run_tag "cookbook_loss_${loss}_g0_none_mlp64" \
    --policy-losses "$loss" "${sn_extra[@]}" \
    --seeds "${F_SEEDS[@]}" --bias-configs none \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 0 \
    --policy-transform linear+mlp --mlp-hidden 64
  # SoftAND γ=2 high
  run_tag "cookbook_loss_${loss}_softand_g2_high_lin" \
    --policy-losses "$loss" "${sn_extra[@]}" \
    --seeds "${N_SEEDS[@]}" --bias-configs high \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 2 \
    --policy-transform linear
  run_tag "cookbook_loss_${loss}_softand_g2_high_mlp64" \
    --policy-losses "$loss" "${sn_extra[@]}" \
    --seeds "${N_SEEDS[@]}" --bias-configs high \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma 2 \
    --policy-transform linear+mlp --mlp-hidden 64
}

{
  echo "===== COOKBOOK LOSS CONFIRM $(date -Iseconds) ====="
  run_loss_pair sndr
  run_loss_pair ipw
  echo "===== COOKBOOK LOSS CONFIRM HPO DONE $(date -Iseconds) ====="
} 2>&1 | tee -a "$LOG"
