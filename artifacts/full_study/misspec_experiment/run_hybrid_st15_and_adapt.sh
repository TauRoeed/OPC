#!/bin/bash
# SoftThresh τ=1.5 hybrid H2 (fixed f*=0.5) + lean adaptive hybrid pilot on R*.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_st15_adapt.log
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
  --policy-transform linear
  --num-gpus 4
  --max-workers 2
  --min-workers 1
  --skip-completed
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
)

ST15_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
RSTAR_SPEC='s=1,m=4,psi=tanh'

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

{
  echo "===== HYBRID SoftThresh + ADAPT QUEUE $(date -Iseconds) ====="
} | tee -a "$LOG"

# --- H2 SoftThresh τ=1.5 confirmatory: fixed f=0.5 @ γ∈{0,100}, seeds 310–319 ---
for g in 0 100; do
  kind=softthresh; spec="$ST15_SPEC"
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1_st15_g${g}" \
    --seeds 310 311 312 313 314 315 316 317 318 319 \
    --methods opc nll nll_dr hybrid_seq_f0.5 \
    --stage confirmatory \
    --residual-kind "$kind" \
    --residual-spec "$spec" \
    --residual-gamma "$g"
done

# --- Lean adaptive pilot: R* γ∈{0,0.5}, seeds 300–304 ---
for g in 0 0.5; do
  kind=rstar; spec="$RSTAR_SPEC"
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1_adapt_rstar_g${g}" \
    --seeds 300 301 302 303 304 \
    --methods opc nll hybrid_seq_f0.5 hybrid_seq_adapt \
    --stage development \
    --residual-kind "$kind" \
    --residual-spec "$spec" \
    --residual-gamma "$g"
done

echo "===== SoftThresh + ADAPT QUEUE DONE $(date -Iseconds) =====" | tee -a "$LOG"
