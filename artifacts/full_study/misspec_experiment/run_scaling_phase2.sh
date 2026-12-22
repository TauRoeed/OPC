#!/bin/bash
# Scaling Phase 2a — identifying N×γ (seeds 300–309), N_max=400k stage.
# FAMILY=rstar|softthresh selects residual family (default rstar).
# GPU_IDS defaults: rstar→1, softthresh→2 (leave GPU0 for hybrid).
# max-workers=1. See PROTOCOL_LOCKED_scaling_phase2.md.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

FAMILY="${FAMILY:-rstar}"
case "$FAMILY" in
  rstar) GPU_IDS="${GPU_IDS:-1}"; TAG_PREFIX=scale_p2_rstar; KIND=rstar
         SPEC='s=1,m=4,psi=tanh' ;;
  softthresh|st15) FAMILY=softthresh; GPU_IDS="${GPU_IDS:-2}"; TAG_PREFIX=scale_p2_st15
         KIND=softthresh; SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2' ;;
  *) echo "FAMILY must be rstar|softthresh"; exit 2 ;;
esac

LOG=$LOGDIR/scaling_phase2_${FAMILY}.log
STATUS=$LOGDIR/scaling_phase2_${FAMILY}.status

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304 305 306 307 308 309)
SIZES=(25000 100000 400000)
METHODS=(nll opc hybrid_seq_f0.5)
GAMMAS=(2 0.5 0)  # strongest ID first

COMMON=(
  --datasets ml
  --train-sizes "${SIZES[@]}"
  --val-size 20000
  --shared-regression-size 50000
  --nested-train-prefixes
  --reward-data train --crossfit-folds 5
  --n-trials 60
  --lr-range 1e-4 2e-3
  --epochs-range 5 30
  --policy-losses dr
  --opc-gradient direct
  --train-weights none
  --select-weights clip:10
  --learn-logit-scale
  --sampler random
  --skip-completed
  --slim
  --require-cuda
  --stage development
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --methods "${METHODS[@]}"
  --seeds "${SEEDS[@]}"
  --num-gpus 1
  --max-workers 1
  --min-workers 1
  --policy-transform linear
  --bias-configs high
)

run_world() {
  local tag="$1"; shift
  local label="$1"; shift
  {
    echo "===== PHASE2a ${label} tag=${tag} $(date -Iseconds) ====="
    echo "FAMILY=$FAMILY GPU_IDS=$GPU_IDS sizes=${SIZES[*]} seeds=${SEEDS[*]} n_trials=60"
  } | tee -a "$LOG"
  echo "running=${tag} started=$(date -Iseconds) gpu=$GPU_IDS" > "$STATUS"

  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=64g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" \
    "$@" \
    --run-tag "$tag" \
    2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== PHASE2a ${label} END rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

{
  echo "===== SCALING PHASE2a START family=$FAMILY $(date -Iseconds) ====="
  echo "protocol=PROTOCOL_LOCKED_scaling_phase2.md N_max=400k stage sizes"
} | tee "$LOG"

for g in "${GAMMAS[@]}"; do
  tag="${TAG_PREFIX}_g${g}"
  run_world "$tag" "${FAMILY}_g${g}" \
    --residual-kind "$KIND" --residual-spec "$SPEC" --residual-gamma "$g" \
    || echo "WARN: $tag rc nonzero; continuing" | tee -a "$LOG"
done

echo "===== SCALING PHASE2a ALL DONE family=$FAMILY $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=0 family=$FAMILY" > "$STATUS"

# densify on same tags (N_max still 400k)
echo "===== PHASE2 FILL launch family=$FAMILY $(date -Iseconds) =====" | tee -a "$LOG"
FAMILY="$FAMILY" GPU_IDS="$GPU_IDS" bash "$ROOT/run_scaling_phase2_fill.sh"
