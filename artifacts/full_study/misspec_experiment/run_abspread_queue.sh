#!/bin/bash
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/abspread_queue.log
mkdir -p "$ROOT/logs"
{
  echo "===== ABSPREAD QUEUE START $(date -Iseconds) ====="
} | tee -a "$LOG"

bash "$ROOT/run_abspread_phase0a.sh" 2>&1 | tee -a "$LOG"

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_abspread_probe.py \
  2>&1 | tee -a "$LOG" | tee "$ROOT/logs/abspread_decision.txt"

DEC=$(grep '^DECISION=' "$ROOT/logs/abspread_decision.txt" | tail -1 | cut -d= -f2-)
echo "Decision: $DEC" | tee -a "$LOG"
if [[ "$DEC" != "run_lean_models" ]]; then
  echo "A1 failed — stopping before lean models" | tee -a "$LOG"
  exit 0
fi

echo "Waiting for free GPUs before lean models..." | tee -a "$LOG"
bash "$ROOT/run_abspread_lean_models.sh" 2>&1 | tee -a "$LOG"
echo "===== ABSPREAD QUEUE DONE $(date -Iseconds) =====" | tee -a "$LOG"
