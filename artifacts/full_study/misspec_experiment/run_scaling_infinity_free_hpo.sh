#!/bin/bash
# Free-HPO recheck of infinity SoftAND (and optional SoftThresh) at mega-N.
# Tests whether locked-schedule OPC reappearance at mild γ is an HPO artifact.
#
# Usage:
#   FAMILY=softand GAMMA=0.5 GPU_IDS=0 bash run_scaling_infinity_free_hpo.sh
#   FAMILY=softand GAMMA=2   GPU_IDS=1 bash run_scaling_infinity_free_hpo.sh
#   FAMILY=softthresh GAMMA=0.5 GPU_IDS=2 bash run_scaling_infinity_free_hpo.sh
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

GPU_IDS="${GPU_IDS:-0}"
FAMILY="${FAMILY:?softand|softthresh}"
GAMMA="${GAMMA:?0.5|2}"
WORKERS="${WORKERS:-1}"
N_TRIALS="${N_TRIALS:-60}"

case "$FAMILY" in
  softand)
    RK=softand
    RS='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
    TAG="scale_inf_free_softand_g${GAMMA}"
    # Flip region for mild γ; γ=2 control uses same sizes.
    SIZES=(1600000 3200000)
    ;;
  softthresh|st15)
    RK=softthresh
    RS='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
    TAG="scale_inf_free_st15_g${GAMMA}"
    SIZES=(3200000)
    ;;
  *) echo "FAMILY must be softand or softthresh"; exit 1 ;;
esac

LOG=$LOGDIR/scaling_${TAG}.log
STATUS=$LOGDIR/scaling_${TAG}.status
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDS" | tr -d ' ')
if [[ "${used:-0}" -gt 500 ]]; then
  echo "ABORT: GPU${GPU_IDS} busy (${used}MiB)" | tee -a "$LOG"
  exit 1
fi

SEEDS=(300 301 302 303 304 305 306 307 308 309)

: > "$LOG"
echo "running=${TAG} started=$(date -Iseconds) gpu=$GPU_IDS workers=$WORKERS n_trials=$N_TRIALS free_hpo=1" > "$STATUS"
echo "===== INF FREE-HPO ${TAG} $(date -Iseconds) sizes=${SIZES[*]} n_trials=$N_TRIALS =====" | tee -a "$LOG"
set +e
docker run --rm --gpus "device=${GPU_IDS}" --shm-size=128g \
  -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
  -v /home/roee/git-repos/OPC:/app -w /app \
  opc:gpu -m training.run_full_study_parallel \
  --datasets ml --train-sizes "${SIZES[@]}" --val-size 20000 \
  --shared-regression-size 50000 --nested-train-prefixes \
  --reward-data train --crossfit-folds 5 \
  --n-trials "$N_TRIALS" \
  --lr-range 1e-4 2e-3 --epochs-range 5 30 \
  --policy-losses dr --opc-gradient direct \
  --train-weights none --select-weights clip:10 --learn-logit-scale \
  --sampler random --skip-completed --slim --require-cuda \
  --stage development --emb-dir BPR/embeddings --out-dir artifacts/full_study \
  --methods nll opc hybrid_seq_f0.5 --seeds "${SEEDS[@]}" \
  --num-gpus 1 --max-workers "$WORKERS" --min-workers 1 \
  --policy-transform linear --bias-configs high \
  --residual-kind "$RK" --residual-spec "$RS" --residual-gamma "$GAMMA" \
  --run-tag "$TAG" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "===== INF FREE-HPO END ${TAG} rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=$rc" > "$STATUS"
exit "$rc"
