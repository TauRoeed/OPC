#!/bin/bash
# Kuairand/kuairec Phase-1 (mlsize recipe) + hybrid; extend anime/myket/ml hybrid seeds to 20.
# GPUs 0,1 only (2,3 occupied by vLLM). No CausE/BLOB.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/kuai_p1_seed_extend.log
STATUS=$ROOT/logs/kuai_p1_seed_extend.status
mkdir -p "$ROOT/logs"

RSTAR_SPEC='s=1,m=4,psi=tanh'
RSTAR_SPEC_075='s=1,m=4,psi=tanh,catalog_amp=0.75'
METHODS=(opc nll nll_dr hybrid_seq_f0.5)

# Existing 310-319 + new 320-329 for CI; kuai gets full 20 from the start
SEEDS_EXT=(310 311 312 313 314 315 316 317 318 319 320 321 322 323 324 325 326 327 328 329)
SEEDS_ML_EXT=(300 301 302 303 304 305 306 307 308 309 310 311 312 313 314 315 316 317 318 319)

COMMON_BASE=(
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
  --methods "${METHODS[@]}"
  --policy-transform linear
  --num-gpus 2
  --max-workers 2
  --min-workers 1
  --skip-completed
  --stage confirmatory
  --slim
  --require-cuda
  --out-dir artifacts/full_study
)

echo "queued=$(date -Iseconds)" > "$STATUS"
{
  echo "===== QUEUE START $(date -Iseconds) ====="
  echo "GPUs: CUDA_VISIBLE_DEVICES=0,1  methods=${METHODS[*]}"
  echo "Plan:"
  echo "  1) kuairand mlsize amp=1 γ∈{0,0.5} seeds 310-329"
  echo "  2) kuairec  mlsize amp=0.75 γ∈{0,0.5} seeds 310-329"
  echo "  3) anime full emb γ∈{0,0.6} seeds 310-329 (skip done)"
  echo "  4) myket full emb γ∈{0,0.5} seeds 310-329 (skip done)"
  echo "  5) ml hybrid H1 tags γ∈{0,0.5} seeds 300-319 (skip done; add hybrid_seq_f0.5)"
} | tee -a "$LOG"

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=$tag started=$(date -Iseconds)" > "$STATUS"
  # shellcheck disable=SC2086
  if CUDA_VISIBLE_DEVICES=0,1 docker run --rm --gpus '"device=0,1"' --shm-size=128g \
    -e CUDA_VISIBLE_DEVICES=0,1 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON_BASE[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  then
    echo "===== END $tag rc=0 $(date -Iseconds) =====" | tee -a "$LOG"
    echo "last_ok=$tag ended=$(date -Iseconds)" > "$STATUS"
    return 0
  else
    local rc=${PIPESTATUS[0]:-1}
    echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
    echo "FAILED=$tag rc=$rc ended=$(date -Iseconds)" | tee -a "$STATUS"
    return "$rc"
  fi
}

# --- 1/2 kuairand mlsize ---
run_arm "nlres_p1_kuairand_rstar_g0" \
  --datasets kuairand \
  --emb-dir BPR/embeddings_mlsize \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind none \
  --residual-gamma 0 \
  --seeds "${SEEDS_EXT[@]}"

run_arm "nlres_p1_kuairand_rstar_g0.5" \
  --datasets kuairand \
  --emb-dir BPR/embeddings_mlsize \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind rstar \
  --residual-gamma 0.5 \
  --seeds "${SEEDS_EXT[@]}"

# --- 2/2 kuairec mlsize + amp 0.75 ---
run_arm "nlres_p1_kuairec_rstar_g0" \
  --datasets kuairec \
  --emb-dir BPR/embeddings_mlsize \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind none \
  --residual-gamma 0 \
  --seeds "${SEEDS_EXT[@]}"

run_arm "nlres_p1_kuairec_rstar_g0.5" \
  --datasets kuairec \
  --emb-dir BPR/embeddings_mlsize \
  --residual-spec "$RSTAR_SPEC_075" \
  --residual-kind rstar \
  --residual-gamma 0.5 \
  --seeds "${SEEDS_EXT[@]}"

# --- anime seed extend (full emb, γ*=0.6) ---
run_arm "nlres_p1_anime_rstar_g0" \
  --datasets anime \
  --emb-dir BPR/embeddings \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind none \
  --residual-gamma 0 \
  --seeds "${SEEDS_EXT[@]}"

run_arm "nlres_p1_anime_rstar_g0.6" \
  --datasets anime \
  --emb-dir BPR/embeddings \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind rstar \
  --residual-gamma 0.6 \
  --seeds "${SEEDS_EXT[@]}"

# --- myket seed extend ---
run_arm "nlres_p1_myket_rstar_g0" \
  --datasets myket \
  --emb-dir BPR/embeddings \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind none \
  --residual-gamma 0 \
  --seeds "${SEEDS_EXT[@]}"

run_arm "nlres_p1_myket_rstar_g0.5" \
  --datasets myket \
  --emb-dir BPR/embeddings \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind rstar \
  --residual-gamma 0.5 \
  --seeds "${SEEDS_EXT[@]}"

# --- ml hybrid seed extend on dedicated H1 tags (include opc/nll/hybrid for DiD) ---
# Use new tags so we don't clash with old f0.25/f0.75-only manifests; skip-completed
# still fine for fresh tags. Pull opc/nll from p1 where possible? Cleaner: full methods
# under nlres_h1_rstar_f05_* with 20 seeds.
run_arm "nlres_h1_rstar_f05_g0" \
  --datasets ml \
  --emb-dir BPR/embeddings \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind none \
  --residual-gamma 0 \
  --seeds "${SEEDS_ML_EXT[@]}"

run_arm "nlres_h1_rstar_f05_g0.5" \
  --datasets ml \
  --emb-dir BPR/embeddings \
  --residual-spec "$RSTAR_SPEC" \
  --residual-kind rstar \
  --residual-gamma 0.5 \
  --seeds "${SEEDS_ML_EXT[@]}"

{
  echo "===== QUEUE ALL DONE $(date -Iseconds) ====="
} | tee -a "$LOG"
echo "DONE=$(date -Iseconds)" > "$STATUS"
