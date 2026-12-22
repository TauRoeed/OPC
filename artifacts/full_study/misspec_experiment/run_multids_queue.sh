#!/bin/bash
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
{
  echo "===== MULTI-DS QUEUE START $(date -Iseconds) ====="
} | tee -a "$LOGDIR/multids_queue.log"

bash "$ROOT/run_multids_phase0a_densify.sh" 2>&1 | tee -a "$LOGDIR/multids_queue.log"

# Re-read passers after densify
PASSERS=$(docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu -c "
import json
g=json.load(open('artifacts/full_study/misspec_experiment/phase0a_multids/phase0a_gates_by_dataset.json'))
print(' '.join(g.get('passers') or []))
")
echo "PASSERS after densify: $PASSERS" | tee -a "$LOGDIR/multids_queue.log"
if [[ -z "$PASSERS" ]]; then
  echo "No passers — skip Phase-1" | tee -a "$LOGDIR/multids_queue.log"
  exit 1
fi
# Phase-1 for all passers (script reads gates json)
bash "$ROOT/run_multids_phase1_hybrid.sh" 2>&1 | tee -a "$LOGDIR/multids_queue.log"
echo "===== MULTI-DS QUEUE DONE $(date -Iseconds) =====" | tee -a "$LOGDIR/multids_queue.log"
