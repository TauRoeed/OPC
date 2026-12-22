#!/bin/bash
# After wave-1 (bias=none + mlp64 extend) frees GPUs, launch mlp256 extend, DM ablations, oracles.
set -euo pipefail
ROOT=/home/roee/git-repos/OPC/artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/review_followup_queue.log
mkdir -p "$ROOT/logs"
echo "===== REVIEW FOLLOWUP QUEUE START $(date -Iseconds) =====" | tee -a "$LOG"

wait_gpu() {
  local gpu="$1"
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
    # also require no docker container claiming this GPU via our status files is tricky; memory is enough
    if [[ "${used:-0}" -lt 500 ]]; then
      # brief settle
      sleep 15
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
      if [[ "${used:-0}" -lt 500 ]]; then
        echo "GPU${gpu} free (${used}MiB) $(date -Iseconds)" | tee -a "$LOG"
        return 0
      fi
    fi
    sleep 60
  done
}

# Prefer GPU3 first for mlp256 (same family as mlp64), then 0/1/2 for DM+oracles
wait_gpu 3
echo "launch mlp256 extend on GPU3" | tee -a "$LOG"
HIDDEN=256 GAMMA=2 GPU_IDS=3 WORKERS=2 bash "$ROOT/run_scaling_softand_mlp_extend.sh" \
  >> "$ROOT/logs/nohup_mlp256_extend.out" 2>&1 || echo "mlp256 rc=$?" | tee -a "$LOG"

wait_gpu 0
echo "launch DM γ=0 on GPU0" | tee -a "$LOG"
GAMMA=0 GPU_IDS=0 WORKERS=2 bash "$ROOT/run_scaling_softand_dm_ablation.sh" \
  >> "$ROOT/logs/nohup_dm_g0.out" 2>&1 || echo "dm_g0 rc=$?" | tee -a "$LOG"

wait_gpu 1
echo "launch DM γ=2 on GPU1" | tee -a "$LOG"
GAMMA=2 GPU_IDS=1 WORKERS=2 bash "$ROOT/run_scaling_softand_dm_ablation.sh" \
  >> "$ROOT/logs/nohup_dm_g2.out" 2>&1 || echo "dm_g2 rc=$?" | tee -a "$LOG"

wait_gpu 2
echo "launch SoftAND class oracles on GPU2" | tee -a "$LOG"
GPU_IDS=2 bash "$ROOT/run_softand_class_oracles.sh" \
  >> "$ROOT/logs/nohup_softand_oracles.out" 2>&1 || echo "oracles rc=$?" | tee -a "$LOG"

echo "===== REVIEW FOLLOWUP QUEUE DONE $(date -Iseconds) =====" | tee -a "$LOG"
