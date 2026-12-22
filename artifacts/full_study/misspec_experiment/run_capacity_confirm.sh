#!/bin/bash
# Confirmatory capacity × misspec (PROTOCOL_DRAFT_capacity_confirm.md)
# - Extend lean R*/ST tags to seeds 310-339 (n=40)
# - SoftAND* × γ∈{0,0.5,1,2,10} × mlp{64,256}
# - R*/ST new γ∈{1,10} × mlp{64,256}
# Linear refs = nlres_grid_ml_* (not re-run).
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/capacity_confirm_${WORKER_ID:-main}.log
QUEUE=$LOGDIR/capacity_confirm_queue.txt
PROGRESS=$LOGDIR/capacity_confirm_progress_${WORKER_ID:-main}.txt
STATUS=$LOGDIR/capacity_confirm.status

GPU_IDS="${GPU_IDS:-0}"
N_GPUS=$(awk -F',' '{print NF}' <<<"$GPU_IDS")
GPU_MAX_WORKERS="${GPU_MAX_WORKERS:-1}"
# Full confirmatory seed range; --skip-completed keeps lean 300-309.
SEEDS=($(seq 300 339))
METHODS=(opc nll hybrid_seq_f0.5)

RSTAR_SPEC='s=1,m=4,psi=tanh'
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
ST15_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'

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
  --skip-completed
  --slim
  --require-cuda
  --stage confirmatory
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --methods "${METHODS[@]}"
  --seeds "${SEEDS[@]}"
  --num-gpus "$N_GPUS"
  --max-workers "$GPU_MAX_WORKERS"
  --min-workers 1
)

build_queue() {
  : > "$QUEUE"
  emit() {
    local short="$1" rk="$2" spec="$3" g="$4" hid="$5"
    local tag="nlres_cap_${short}_g${g}_mlp${hid}"
    echo "${tag}|${rk}|${spec}|${g}|${hid}" >> "$QUEUE"
  }
  # Extend lean cells (R* / SoftThresh @ 0,0.5,2)
  for g in 0 0.5 2; do
    for hid in 64 256; do
      emit rstar rstar "$RSTAR_SPEC" "$g" "$hid"
      emit st15 softthresh "$ST15_SPEC" "$g" "$hid"
    done
  done
  # SoftAND* full γ grid
  for g in 0 0.5 1 2 10; do
    for hid in 64 256; do
      emit softand softand "$SOFTAND_SPEC" "$g" "$hid"
    done
  done
  # Extra γ for R* / SoftThresh
  for g in 1 10; do
    for hid in 64 256; do
      emit rstar rstar "$RSTAR_SPEC" "$g" "$hid"
      emit st15 softthresh "$ST15_SPEC" "$g" "$hid"
    done
  done
  echo "capacity_confirm_queue=$(wc -l < "$QUEUE") built=$(date -Iseconds)" | tee -a "$LOG" | tee "$STATUS"
}

run_one() {
  local line="$1"
  IFS='|' read -r tag rk spec g hid <<<"$line"
  local kind="$rk"
  if [[ "$g" == "0" || "$g" == "0.0" ]]; then kind=none; fi
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=$tag started=$(date -Iseconds)" > "$STATUS"
  set +e
  docker run --rm --gpus all --shm-size=64g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" \
    --policy-transform linear+mlp --mlp-hidden "$hid" \
    --residual-kind "$kind" --residual-spec "$spec" --residual-gamma "$g" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return 0
}

claim_and_run() {
  while true; do
    local claimed_any=0
    while IFS= read -r line; do
      [[ -z "$line" ]] && continue
      local tag="${line%%|*}"
      local claimed=0
      {
        flock 9
        if grep -Rqx "$tag" "$LOGDIR" --include='capacity_confirm_progress_*.txt' 2>/dev/null; then
          claimed=1
        else
          echo "$tag" >> "$PROGRESS"
          claimed=0
        fi
      } 9>>"$LOGDIR/capacity_confirm.lock"
      [[ "$claimed" -eq 1 ]] && continue
      claimed_any=1
      run_one "$line" || true
      break
    done < "$QUEUE"
    [[ "$claimed_any" -eq 0 ]] && break
  done
}

{
  echo "===== CAPACITY CONFIRM $(date -Iseconds) ====="
  echo "GPU_IDS=$GPU_IDS seeds=${SEEDS[*]} methods=${METHODS[*]}"
} | tee -a "$LOG"

if [[ "${FORCE_BUILD_QUEUE:-0}" == "1" ]]; then
  build_queue
elif [[ "${SKIP_BUILD_QUEUE:-0}" == "1" ]]; then
  echo "skip build; queue_lines=$(wc -l < "$QUEUE" 2>/dev/null || echo 0)" | tee -a "$LOG"
elif [[ ! -s "$QUEUE" ]]; then
  {
    flock 8
    [[ -s "$QUEUE" ]] || build_queue
  } 8>>"$LOGDIR/capacity_confirm.lock"
else
  echo "reuse queue_lines=$(wc -l < "$QUEUE")" | tee -a "$LOG"
fi

[[ -s "$QUEUE" ]] || { echo "ERROR: empty capacity confirm queue"; exit 1; }
claim_and_run
echo "===== CAPACITY CONFIRM DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done=$(date -Iseconds)" > "$STATUS"
