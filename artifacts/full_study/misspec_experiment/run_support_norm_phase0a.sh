#!/bin/bash
# C2 support-normalized φ Phase-0a (PROTOCOL_DRAFT_support_norm.md).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
K="${1:-1766}"
OUT_ROOT=$ROOT/phase0a_support_norm/k${K}
LOGDIR=$ROOT/logs
mkdir -p "$OUT_ROOT" "$LOGDIR"
THREADS_PER_JOB="${THREADS_PER_JOB:-10}"

# wait until at least one GPU has <2GiB used (other users may hold vLLM)
wait_gpu() {
  local want="$1"
  while true; do
    free=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F', ' -v w="$want" '$1==w && $2<2048 {print $1}')
    if [[ -n "${free:-}" ]]; then echo "$want"; return 0; fi
    echo "[wait] GPU $want busy $(date -Iseconds)" | tee -a "$LOGDIR/phase0a_support_k${K}.nohup"
    sleep 60
  done
}

DATASETS=(ml anime kuairand kuairec)
PIDS=()
for i in "${!DATASETS[@]}"; do
  ds="${DATASETS[$i]}"
  gpu=$((i % 4))
  out="$OUT_ROOT/$ds"
  log="$LOGDIR/phase0a_support_k${K}_${ds}.log"
  mkdir -p "$out"
  {
    echo "===== SUPPORT_NORM k=$K $ds GPU=$gpu $(date -Iseconds) ====="
  } | tee -a "$log"
  (
    wait_gpu "$gpu"
    docker run --rm --gpus "device=$gpu" --shm-size=32g \
      -e CUDA_VISIBLE_DEVICES=0 \
      -e OMP_NUM_THREADS="$THREADS_PER_JOB" \
      -e MKL_NUM_THREADS="$THREADS_PER_JOB" \
      -e OPENBLAS_NUM_THREADS="$THREADS_PER_JOB" \
      -e NUMEXPR_NUM_THREADS="$THREADS_PER_JOB" \
      -e TORCH_NUM_THREADS="$THREADS_PER_JOB" \
      -v /home/roee/git-repos/OPC:/app -w /app \
      opc:gpu -m training.misspec_phase0a \
      --datasets "$ds" \
      --seeds 200 201 202 \
      --bias-configs high \
      --gammas 0 0.25 0.5 0.6 1.0 \
      --kinds rstar nc1 \
      --residual-spec s=1,m=4,psi=tanh \
      --phi-norm support_topk \
      --support-k "$K" \
      --emb-dir BPR/embeddings \
      --ctr 0.05 \
      --out "$out"
  ) 2>&1 | tee -a "$log" &
  PIDS+=($!)
  echo "queued $ds pid=${PIDS[-1]} gpu=$gpu k=$K"
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=1
done

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase0a_multids.py \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT" \
  2>&1 | tee "$LOGDIR/phase0a_support_k${K}_gates.txt"

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_support_norm.py \
  --k "$K" \
  2>&1 | tee -a "$LOGDIR/phase0a_support_k${K}_compare.txt"

echo "===== SUPPORT_NORM k=$K ALL DONE rc=$rc $(date -Iseconds) ====="
exit $rc
