#!/bin/bash
# Kuairand/kuairec Phase-1 on FULL BPR/embeddings (not mlsize).
# Distinct tags *_full_* so mlsize artifacts are not confused/skipped.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/kuai_p1_FULL.log
STATUS=$ROOT/logs/kuai_p1_FULL.status
mkdir -p "$ROOT/logs"

RSTAR_SPEC='s=1,m=4,psi=tanh'
METHODS=(opc nll nll_dr hybrid_seq_f0.5)
SEEDS=(310 311 312 313 314 315 316 317 318 319 320 321 322 323 324 325 326 327 328 329)

COMMON=(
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
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --residual-spec "$RSTAR_SPEC"
  --seeds "${SEEDS[@]}"
)

echo "waiting=$(date -Iseconds)" > "$STATUS"
{
  echo "===== FULL-EMB KUAI QUEUE START $(date -Iseconds) ====="
  echo "emb=BPR/embeddings (FULL catalog)  amp=1  methods=${METHODS[*]}  seeds=310-329"
  echo "Waiting for >=2 GPUs with >=35000 MiB free..."
} | tee -a "$LOG"

# wait for GPUs
while true; do
  mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0>=35000) print $1}')
  if [[ ${#FREE[@]} -ge 2 ]]; then
    GPU0=${FREE[0]}; GPU1=${FREE[1]}
    echo "GPUs ready: $GPU0,$GPU1 ($(date -Iseconds))" | tee -a "$LOG"
    break
  fi
  echo "still waiting ($(date -Iseconds)); free_ok=${#FREE[@]}" | tee -a "$LOG"
  echo "waiting=$(date -Iseconds) free_gpus=${#FREE[@]}" > "$STATUS"
  sleep 120
done

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=$tag started=$(date -Iseconds) gpus=$GPU0,$GPU1" > "$STATUS"
  set +e
  CUDA_VISIBLE_DEVICES=$GPU0,$GPU1 docker run --rm --gpus "\"device=$GPU0,$GPU1\"" --shm-size=128g \
    -e CUDA_VISIBLE_DEVICES=0,1 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  if [[ $rc -ne 0 ]]; then
    echo "FAILED=$tag rc=$rc ended=$(date -Iseconds)" | tee -a "$STATUS"
    return $rc
  fi
  echo "last_ok=$tag ended=$(date -Iseconds)" > "$STATUS"
  return 0
}

run_arm "nlres_p1_kuairand_full_rstar_g0" \
  --datasets kuairand --residual-kind none --residual-gamma 0

run_arm "nlres_p1_kuairand_full_rstar_g0.5" \
  --datasets kuairand --residual-kind rstar --residual-gamma 0.5

run_arm "nlres_p1_kuairec_full_rstar_g0" \
  --datasets kuairec --residual-kind none --residual-gamma 0

run_arm "nlres_p1_kuairec_full_rstar_g0.5" \
  --datasets kuairec --residual-kind rstar --residual-gamma 0.5

echo "===== FULL-EMB KUAI QUEUE ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "DONE=$(date -Iseconds)" > "$STATUS"
