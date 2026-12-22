#!/bin/bash
# Denser γ grid + more seeds for SoftAND* / SoftThresh τ1.5 / R* hybrid (f*=0.5).
# SoftThresh@0.5 included. Uses free GPUs 2–3 (0–1 occupied by vLLM).
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_gamma_grid.log
mkdir -p artifacts/full_study/misspec_experiment/logs

# Prefer free GPUs (0–1 currently hold vLLM). Override with CUDA_VISIBLE_DEVICES if needed.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}"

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
  --policy-transform linear
  --num-gpus 2
  --max-workers 2
  --min-workers 1
  --skip-completed
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
)

RSTAR_SPEC='s=1,m=4,psi=tanh'
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
ST15_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
# n=20 confirmatory-aligned seeds
SEEDS=(300 301 302 303 304 305 306 307 308 309 310 311 312 313 314 315 316 317 318 319)
METHODS=(opc nll hybrid_seq_f0.5)

# SoftThresh/SoftAND dense dial (includes γ=0.5); γ=0 shared baseline
LATENT_GAMMAS=(0 0.25 0.5 0.75 1 2 4 10 100)
# R* already has 0 & 0.5 @ n=20 (f05 tags); fill mid/transition points
RSTAR_GAMMAS=(0.25 0.75 1 2 4)

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES -e CUDA_VISIBLE_DEVICES \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

{
  echo "===== HYBRID GAMMA GRID QUEUE $(date -Iseconds) ====="
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "seeds ${SEEDS[*]}"
  echo "latent gammas ${LATENT_GAMMAS[*]}"
  echo "rstar gammas ${RSTAR_GAMMAS[*]}"
} | tee -a "$LOG"

# --- SoftThresh τ1.5 (priority: γ=0.5 first via ordered list) ---
for g in "${LATENT_GAMMAS[@]}"; do
  kind=softthresh; spec="$ST15_SPEC"
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1_st15_g${g}" \
    --seeds "${SEEDS[@]}" \
    --methods "${METHODS[@]}" \
    --stage confirmatory \
    --residual-kind "$kind" \
    --residual-spec "$spec" \
    --residual-gamma "$g" || true
done

# --- SoftAND* ---
# Existing nlres_h1_softand_g{0,0.5,100} hold old all-f cfg keys → use h1b tags for n=20.
# Fresh mid γ keep h1 tags; seed-extend cells use h1b.
for g in "${LATENT_GAMMAS[@]}"; do
  kind=softand; spec="$SOFTAND_SPEC"
  if [[ "$g" == "0" ]]; then kind=none; fi
  tag="nlres_h1_softand_g${g}"
  case "$g" in
    0|0.5|100) tag="nlres_h1b_softand_g${g}" ;;
  esac
  run_arm "$tag" \
    --seeds "${SEEDS[@]}" \
    --methods "${METHODS[@]}" \
    --stage confirmatory \
    --residual-kind "$kind" \
    --residual-spec "$spec" \
    --residual-gamma "$g" || true
done

# --- R* extra γ (use f05 tag family for consistency with n=20 baseline) ---
for g in "${RSTAR_GAMMAS[@]}"; do
  run_arm "nlres_h1_rstar_f05_g${g}" \
    --seeds "${SEEDS[@]}" \
    --methods "${METHODS[@]}" \
    --stage confirmatory \
    --residual-kind rstar \
    --residual-spec "$RSTAR_SPEC" \
    --residual-gamma "$g" || true
done

echo "===== HYBRID GAMMA GRID DONE $(date -Iseconds) =====" | tee -a "$LOG"

# Refresh learner CIs + reward-ratio table
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_hybrid_by_cell.py \
  2>&1 | tee -a "$LOG" || true
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/measure_reward_ratios.py \
  2>&1 | tee -a "$LOG" || true
