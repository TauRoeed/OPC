#!/bin/bash
# Scaling laws P0-A3a: nested NLL floor pilot (select-on-NLL; locked schedule; no free HPO).
# Worlds: γ=0 + R* γ=2. Seeds 100–102. N ∈ {100k,400k,800k,1.6M}. GPU2 only.
# See SCALING_LAWS_RUN_PLAN.md v1.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/scaling_a3a.log
STATUS=$LOGDIR/scaling_a3a.status

# Preflight: abort if GPU2 busy
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU2 memory.used=${used}MiB (need idle). Pin CUDA_VISIBLE_DEVICES=2." | tee -a "$LOG"
  exit 1
fi

GPU_IDS="${GPU_IDS:-2}"
RSTAR_SPEC='s=1,m=4,psi=tanh'
# Locked schedule ≈ median 100k winners (narrow band → n_trials=1 is deterministic-ish).
COMMON=(
  --datasets ml
  --train-sizes 100000 400000 800000 1600000
  --val-size 20000
  --shared-regression-size 50000
  --nested-train-prefixes
  --n-trials 1
  --lr-range 5e-4 5e-4
  --epochs-range 15 15
  --policy-losses dr
  --opc-gradient direct
  --train-weights none
  --select-weights clip:10
  --learn-logit-scale
  --sampler random
  --bias-configs high
  --skip-completed
  --slim
  --require-cuda
  --stage development
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --methods nll
  --seeds 100 101 102
  --num-gpus 1
  --max-workers 1
  --min-workers 1
)

run_one() {
  local tag="$1" kind="$2" g="$3"
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=$tag started=$(date -Iseconds)" > "$STATUS"
  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=64g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" \
    --policy-transform linear \
    --residual-kind "$kind" --residual-spec "$RSTAR_SPEC" --residual-gamma "$g" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return "$rc"
}

{
  echo "===== SCALING A3a $(date -Iseconds) ====="
  echo "GPU_IDS=$GPU_IDS nested=1 methods=nll seeds=100-102"
} | tee -a "$LOG"

# γ=0 first (kind=none), then R* γ=2
run_one "scale_a3a_g0" none 0
run_one "scale_a3a_rstar_g2" rstar 2

echo "===== SCALING A3a DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done=$(date -Iseconds)" > "$STATUS"
