#!/bin/bash
# Keep GPUs busy: ML surrogate → anime Δ_RP → kuai HPO → (eval later) + W0@25k fill.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/cookbook_pipeline_next.log
ETA=$ROOT/COOKBOOK_NEXT_RUNS_ETA.md
mkdir -p "$ROOT/logs"

stamp() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "[$(stamp)] $*" | tee -a "$LOG"; }

wait_ml_surrogate() {
  log "wait ML wellspec surrogate procs..."
  while pgrep -f 'run_cookbook_wellspec_surrogate.py run' >/dev/null 2>&1; do
    n=$(cat "$ROOT/logs/cookbook_wellspec_surrogate_shards"/shard_*.jsonl 2>/dev/null | wc -l || echo 0)
    log "  ML rows=$n"
    sleep 15
  done
  n=$(cat "$ROOT/logs/cookbook_wellspec_surrogate_shards"/shard_*.jsonl 2>/dev/null | wc -l || echo 0)
  log "ML surrogate done rows=$n"
}

summarize_all() {
  log "summarize Δ_RP (ml+anime if present)"
  EXTRA=()
  if ls "$ROOT/logs/cookbook_wellspec_anime_shards"/shard_*.jsonl >/dev/null 2>&1; then
    EXTRA=(--extra-shard-dirs "$ROOT/logs/cookbook_wellspec_anime_shards")
  fi
  PYTHONPATH=. .venv/bin/python "$ROOT/run_cookbook_wellspec_surrogate.py" summarize \
    --shard-dir "$ROOT/logs/cookbook_wellspec_surrogate_shards" \
    --z-grid 0.5 1.0 2.0 "${EXTRA[@]}" | tee -a "$LOG"
}

launch_anime_surrogate() {
  log "launch anime Δ_RP 4 shards"
  mkdir -p "$ROOT/logs/cookbook_wellspec_anime_shards"
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. .venv/bin/python \
      "$ROOT/run_cookbook_wellspec_surrogate.py" run --preset anime \
      --shard $s --num-shards 4 --device cuda \
      > "$ROOT/logs/cookbook_wellspec_anime_s$s.log" 2>&1 &
    log "  anime shard $s pid $!"
  done
  wait
  n=$(cat "$ROOT/logs/cookbook_wellspec_anime_shards"/shard_*.jsonl 2>/dev/null | wc -l || echo 0)
  log "anime surrogate done rows=$n"
}

launch_w0_25k_fill() {
  # Cheap GPU filler: W0 at n=25k × 10 seeds (transfer HPO) while waiting / between big jobs.
  log "launch W0_n25k harden fill (uses cell W0_midN params at train_size override via custom seeds on mvp)"
  # Use harden one_job path by temporarily running SA_null+Noise as light? Better: 4 shards of
  # harden --cells W0_smallN with seeds that re-run is wasteful.
  # Instead run harden2 leftover? Skip if kuai about to take GPUs.
  log "  (W0@25k deferred to dedicated runner if kuai HPO starts immediately)"
}

launch_kuai_hpo() {
  log "launch kuai@mlsize HPO (docker 4 tags)"
  chmod +x "$ROOT/run_cookbook_kuai_lock.sh"
  GPU_IDS=0,1,2,3 bash "$ROOT/run_cookbook_kuai_lock.sh"
  log "kuai HPO finished"
}

{
  log "===== PIPELINE NEXT START ====="
  wait_ml_surrogate
  summarize_all
  launch_anime_surrogate
  summarize_all
  # Update ETA file
  cat > "$ETA" <<EOF
# Cookbook next runs — live ETA

**Updated:** $(stamp)
**Pipeline:** ML surrogate ✓ → anime Δ_RP ✓ → **kuai HPO RUNNING/NEXT**

| # | Item | Status | ETA |
|---|---|---|---|
| 1a | ML Δ_RP | DONE | — |
| 1b | Anime Δ_RP | DONE | — |
| 1c | Freeze z_RP SUMMARY | DONE | see cookbook_wellspec_surrogate_SUMMARY.md |
| 2a | z sensitivity | DONE | cookbook_z_sensitivity_SUMMARY.md |
| 3 | Kuai@mlsize HPO (4 tags) | STARTING | **~45–90 min** |
| 3b | Kuai eval + Δ_RP | after HPO | **+10–15 min** |
| 4 | W0 ladder / held-out | after kuai or interleaved | **+30–60 min** |

Critical path end: **~01:30–02:30 IST** depending on kuai stability.
EOF
  launch_kuai_hpo
  log "===== PIPELINE NEXT: kuai HPO done; kick eval ====="
  if [[ -f "$ROOT/run_cookbook_kuai_eval.py" ]]; then
    for s in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. .venv/bin/python \
        "$ROOT/run_cookbook_kuai_eval.py" run --shard $s --num-shards 4 \
        > "$ROOT/logs/cookbook_kuai_eval_s$s.log" 2>&1 &
    done
    wait
    PYTHONPATH=. .venv/bin/python "$ROOT/run_cookbook_kuai_eval.py" summarize || true
  fi
  log "===== W0 size ladder (30 jobs) ====="
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. .venv/bin/python \
      "$ROOT/run_cookbook_w0_ladder.py" run --shard $s --num-shards 4 \
      > "$ROOT/logs/cookbook_w0_ladder_s$s.log" 2>&1 &
  done
  wait
  PYTHONPATH=. .venv/bin/python "$ROOT/run_cookbook_w0_ladder.py" summarize || true
  log "===== PIPELINE NEXT END ====="
} 2>&1 | tee -a "$LOG"
