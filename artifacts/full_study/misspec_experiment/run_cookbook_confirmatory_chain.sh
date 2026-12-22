#!/bin/bash
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/cookbook_confirmatory_chain.log
ETA=$ROOT/COOKBOOK_NEXT_RUNS_ETA.md
mkdir -p "$ROOT/logs"

stamp() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "[$(stamp)] $*" | tee -a "$LOG"; }

{
  log "===== CONFIRMATORY RESUME (skip W0; already 30/30) ====="
  cat > "$ETA" <<EOT
# Cookbook next runs — live ETA

**Updated:** $(stamp)

| Item | Status | ETA |
|---|---|---|
| W0 ladder | **DONE** (30/30) | — |
| Kuairand@mlsize HPO+eval | **RUNNING** | **~45–90 min** |
| OPC sndr+ipw fair HPO (8 tags) | queued | **~1.5–3 h after** |
EOT

  log "===== kuairand HPO ====="
  chmod +x "$ROOT/run_cookbook_kuairand_lock.sh"
  GPU_IDS=0,1,2,3 bash "$ROOT/run_cookbook_kuairand_lock.sh"
  log "===== kuairand eval ====="
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. .venv/bin/python \
      "$ROOT/run_cookbook_kuairand_eval.py" run --shard $s --num-shards 4 \
      > "$ROOT/logs/cookbook_kuairand_eval_s$s.log" 2>&1 &
  done
  wait
  PYTHONPATH=. .venv/bin/python "$ROOT/run_cookbook_kuairand_eval.py" summarize || true

  log "===== OPC loss confirmatory HPO (sndr then ipw) ====="
  chmod +x "$ROOT/run_cookbook_loss_confirm_lock.sh"
  GPU_IDS=0,1,2,3 bash "$ROOT/run_cookbook_loss_confirm_lock.sh"

  log "===== CONFIRMATORY CHAIN END ====="
  cat > "$ETA" <<EOT
# Cookbook next runs — live ETA

**Updated:** $(stamp)
**Status:** confirmatory chain finished (W0 + kuairand + sndr/ipw HPO).
EOT
} 2>&1 | tee -a "$LOG"
