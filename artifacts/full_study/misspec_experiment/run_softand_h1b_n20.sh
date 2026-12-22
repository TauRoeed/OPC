#!/bin/bash
# SoftAND* n=20 under clean tags (old nlres_h1_softand_g{0,0.5,100} have cfg clashes).
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_softand_h1b.log
mkdir -p artifacts/full_study/misspec_experiment/logs

# Wait for gamma-grid queue if still running
while pgrep -f 'run_hybrid_gamma_grid.sh' >/dev/null 2>&1; do
  echo "waiting for gamma grid $(date -Iseconds)" | tee -a "$LOG"
  sleep 120
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}"

COMMON=(
  --datasets ml --train-sizes 100000 --val-size 20000 --n-trials 20
  --policy-losses dr --opc-gradient direct --train-weights none --select-weights clip:10
  --learn-logit-scale --sampler random --lr-range 1e-4 2e-3 --epochs-range 5 30
  --bias-configs high --policy-transform linear --num-gpus 2 --max-workers 2 --min-workers 1
  --skip-completed --slim --require-cuda --emb-dir BPR/embeddings --out-dir artifacts/full_study
)
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
SEEDS=(300 301 302 303 304 305 306 307 308 309 310 311 312 313 314 315 316 317 318 319)
METHODS=(opc nll hybrid_seq_f0.5)

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES -e CUDA_VISIBLE_DEVICES \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  echo "===== END $tag rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

{
  echo "===== SoftAND h1b n=20 $(date -Iseconds) ====="
} | tee -a "$LOG"

# γ=100 is owned by the parallel CPU job (hybrid_softand_h1b_g100_cpu) — do not launch here.
for g in 0 0.5; do
  kind=softand
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1b_softand_g${g}" \
    --seeds "${SEEDS[@]}" --methods "${METHODS[@]}" --stage confirmatory \
    --residual-kind "$kind" --residual-spec "$SOFTAND_SPEC" --residual-gamma "$g" || true
done

echo "===== SoftAND h1b GPU (g0,g0.5) DONE $(date -Iseconds); g100 via CPU =====" | tee -a "$LOG"
