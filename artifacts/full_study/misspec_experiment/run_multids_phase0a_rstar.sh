#!/bin/bash
# Multi-dataset Phase-0a oracle gates for R* (misspec-DR-v1).
# Tractable catalogs only (skip lastfm/msd). Anime included for OPC/NLL scope, not CausE.
set -euo pipefail
cd /home/roee/git-repos/OPC
OUT=artifacts/full_study/misspec_experiment/phase0a_multids
LOG=artifacts/full_study/misspec_experiment/logs/phase0a_multids.log
mkdir -p "$OUT" artifacts/full_study/misspec_experiment/logs

{
  echo "===== PHASE0a MULTI-DS R* $(date -Iseconds) ====="
} | tee -a "$LOG"

docker run --rm --gpus all --shm-size=128g \
  -v /home/roee/git-repos/OPC:/app -w /app \
  opc:gpu -m training.misspec_phase0a \
  --datasets kuairec kuairand myket anime \
  --seeds 200 201 202 \
  --bias-configs high \
  --gammas 0 0.25 0.5 1.0 \
  --kinds rstar nc1 \
  --residual-spec s=1,m=4,psi=tanh \
  --emb-dir BPR/embeddings \
  --out "$OUT" \
  --ctr 0.05 \
  2>&1 | tee -a "$LOG"

echo "===== PHASE0a MULTI-DS DONE $(date -Iseconds) =====" | tee -a "$LOG"
# print gate summary
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu -c "
import json
from pathlib import Path
p=Path('$OUT/phase0a_gates.json')
if p.exists():
  g=json.loads(p.read_text())
  print(json.dumps(g.get('recommendation') or g.get('by_cell') or list(g.keys())[:20], indent=2, default=str)[:4000])
else:
  print('no gates json')
" 2>&1 | tee -a "$LOG"
