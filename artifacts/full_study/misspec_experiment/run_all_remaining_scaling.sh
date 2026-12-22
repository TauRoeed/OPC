#!/bin/bash
# After hybrid: bias-axis Wave 3 on GPU0. Phase5 optional after SoftThresh 2b frees GPU1/2.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/all_remaining_queue.log

wait_gpu_free() {
  local gpu="$1"
  local stable=0
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
    if [[ "${used:-0}" -lt 2000 ]]; then
      stable=$((stable+1))
      [[ "$stable" -ge 3 ]] && return 0
    else
      stable=0
    fi
    sleep 60
  done
}

{
  echo "===== ALL-REMAINING QUEUE (bias-first) START $(date -Iseconds) ====="
} | tee -a "$LOG"

echo "waiting hybrid (GPU0)..." | tee -a "$LOG"
while pgrep -f 'run_full_hybrid_grid.sh' >/dev/null 2>&1; do sleep 60; done
wait_gpu_free 0
sleep 30
echo "launch bias axes Wave3 on GPU0 $(date -Iseconds)" | tee -a "$LOG"
GPU_IDS=0 bash "$ROOT/run_scaling_bias_axes.sh" >>"$LOG" 2>&1 || true

echo "waiting SoftThresh phase2b scripts gone for optional Phase5..." | tee -a "$LOG"
while pgrep -f 'run_scaling_phase2b.sh' >/dev/null 2>&1; do sleep 60; done
wait_gpu_free 1
sleep 30
if [[ -x "$ROOT/run_scaling_phase5_confirm.sh" ]]; then
  echo "launch Phase5 on GPU1 $(date -Iseconds)" | tee -a "$LOG"
  GPU_IDS=1 bash "$ROOT/run_scaling_phase5_confirm.sh" >>"$LOG" 2>&1 || true
fi

echo "===== ALL-REMAINING QUEUE DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds)" > "$LOGDIR/all_remaining_queue.status"
