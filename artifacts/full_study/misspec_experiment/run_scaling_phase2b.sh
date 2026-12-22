#!/bin/bash
# Scaling Phase 2b — sparse large-N ladders (new N_max pools; new tags).
# WAVE=800|1600  FAMILY=rstar|softthresh  GPU_IDS=...
# 800: N∈{100k,400k,800k}  tags scale_p2b800_*
# 1600: N∈{400k,800k,1600k} tags scale_p2b1600_*
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

WAVE="${WAVE:-800}"
FAMILY="${FAMILY:-rstar}"
case "$FAMILY" in
  rstar) GPU_IDS="${GPU_IDS:-1}"; KIND=rstar; SPEC='s=1,m=4,psi=tanh' ;;
  softthresh|st15) FAMILY=softthresh; GPU_IDS="${GPU_IDS:-2}"; KIND=softthresh
         SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2' ;;
  *) echo "FAMILY must be rstar|softthresh"; exit 2 ;;
esac

if [[ "$WAVE" == "800" ]]; then
  TAG_PREFIX=scale_p2b800
  SIZES=(100000 400000 800000)
elif [[ "$WAVE" == "1600" ]]; then
  TAG_PREFIX=scale_p2b1600
  SIZES=(400000 800000 1600000)
else
  echo "WAVE must be 800|1600"; exit 2
fi

LOG=$LOGDIR/scaling_phase2b_${WAVE}_${FAMILY}.log
STATUS=$LOGDIR/scaling_phase2b_${WAVE}_${FAMILY}.status

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304 305 306 307 308 309)
METHODS=(nll opc hybrid_seq_f0.5)
GAMMAS=(2 0.5 0)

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
    echo "===== PHASE2b${WAVE} ${label} tag=${tag} $(date -Iseconds) ====="
    echo "FAMILY=$FAMILY GPU=$GPU_IDS sizes=${SIZES[*]} seeds=${SEEDS[*]}"
  } | tee -a "$LOG"
  echo "running=${tag} started=$(date -Iseconds) gpu=$GPU_IDS" > "$STATUS"
  set +e
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== PHASE2b${WAVE} ${label} END rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  echo "done_${tag}=$(date -Iseconds) rc=$rc" >> "$STATUS"
  return "$rc"
}

{
  echo "===== SCALING PHASE2b WAVE=$WAVE family=$FAMILY START $(date -Iseconds) ====="
} | tee "$LOG"

for g in "${GAMMAS[@]}"; do
  if [[ "$FAMILY" == "rstar" ]]; then
    tag="${TAG_PREFIX}_rstar_g${g}"
  else
    tag="${TAG_PREFIX}_st15_g${g}"
  fi
  run_world "$tag" "${FAMILY}_g${g}" \
    --residual-kind "$KIND" --residual-spec "$SPEC" --residual-gamma "$g" \
    || echo "WARN: $tag failed; continuing" | tee -a "$LOG"
done

echo "===== SCALING PHASE2b WAVE=$WAVE family=$FAMILY DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=0 wave=$WAVE family=$FAMILY" > "$STATUS"

# chain 1600 after 800 on same GPU/family
if [[ "$WAVE" == "800" && "${CHAIN_1600:-1}" == "1" ]]; then
  echo "===== chaining WAVE=1600 family=$FAMILY =====" | tee -a "$LOG"
  WAVE=1600 FAMILY="$FAMILY" GPU_IDS="$GPU_IDS" CHAIN_1600=0 \
    bash "$ROOT/run_scaling_phase2b.sh"
fi
