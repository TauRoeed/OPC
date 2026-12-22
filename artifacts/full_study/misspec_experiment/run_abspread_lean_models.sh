#!/bin/bash
# Absolute-spread lean DiD (PROTOCOL_DRAFT_absolute_spread.md §2 Phase B).
# Requires phase0a_abspread/phase0a_gates_by_dataset.json with passers.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
GATES=$ROOT/phase0a_abspread/phase0a_gates_by_dataset.json
LOG=$ROOT/logs/abspread_lean.log
mkdir -p "$ROOT/logs"
KEFF=1766.5

if [[ ! -f "$GATES" ]]; then
  echo "Missing $GATES — run Phase A first" >&2
  exit 1
fi

declare -A SPREAD=(
  [kuairec]=0.166478
  [kuairand]=0.233079
)

mapfile -t PASSERS < <(docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu -c "
import json
g=json.load(open('$GATES'))
for ds in g.get('passers',[]):
  print(ds)
")
if [[ ${#PASSERS[@]} -eq 0 ]]; then
  echo "No absolute-spread passers — skip Phase B (A1 fail)" | tee -a "$LOG"
  exit 2
fi

declare -A GAMMA_MAP=()
while IFS=$'\t' read -r ds gstar; do
  [[ -z "$ds" ]] && continue
  GAMMA_MAP[$ds]=$gstar
done < <(docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu -c "
import json
g=json.load(open('$GATES'))
for ds,gs in (g.get('gamma_star_by_ds') or {}).items():
  if ds in g.get('passers',[]) and gs is not None:
    print(f'{ds}\t{gs}')
")

{
  echo "===== ABSPREAD LEAN $(date -Iseconds) ====="
  echo "passers: ${PASSERS[*]}"
  for ds in "${PASSERS[@]}"; do echo "  $ds gamma*=${GAMMA_MAP[$ds]} spread=${SPREAD[$ds]}"; done
} | tee -a "$LOG"

wait_gpus() {
  local need_mib="${1:-35000}"
  echo "Waiting for >= ${need_mib} MiB free on >=2 GPUs..." | tee -a "$LOG"
  while true; do
    local ok
    ok=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
      | awk -v need="$need_mib" '$1+0 >= need {c++} END {print c+0}')
    if [[ "$ok" -ge 2 ]]; then
      echo "GPUs ready ($(date -Iseconds))" | tee -a "$LOG"
      return 0
    fi
    sleep 90
  done
}

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

wait_gpus 35000

for ds in "${PASSERS[@]}"; do
  gstar="${GAMMA_MAP[$ds]}"
  spread="${SPREAD[$ds]}"
  COMMON=(
    --datasets "$ds"
    --seeds 320 321 322 323 324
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
    --methods opc nll
    --policy-transform linear
    --num-gpus 4
    --max-workers 2
    --min-workers 1
    --skip-completed
    --stage development
    --slim
    --require-cuda
    --emb-dir BPR/embeddings
    --out-dir artifacts/full_study
    --residual-spec s=1,m=4,psi=tanh
    --logging-spread "$spread"
    --best-ctr 0.30
    --logger-greedy-share 0.8
  )
  run_arm "nlres_abspread_lean_${ds}_rstar_g0" \
    "${COMMON[@]}" --residual-kind none --residual-gamma 0
  run_arm "nlres_abspread_lean_${ds}_rstar_g${gstar}" \
    "${COMMON[@]}" --residual-kind rstar --residual-gamma "$gstar"
done

# DiD summary
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu -c "
import json
from pathlib import Path
import pandas as pd
import numpy as np

gates=json.load(open('$GATES'))
rows=[]
for ds in gates.get('passers',[]):
  gstar=gates['gamma_star_by_ds'][ds]
  for g, tag_g in [(0.0, 'g0'), (float(gstar), f'g{gstar}')]:
    tag=f'nlres_abspread_lean_{ds}_rstar_{tag_g}'
    # find arm_values
    cands=list(Path('artifacts/full_study').glob(f'run_{tag}*/**/arm_values.csv'))
    cands += list(Path('artifacts/full_study').glob(f'run_{tag}/arm_values.csv'))
    p=Path(f'artifacts/full_study/run_{tag}/arm_values.csv')
    if not p.exists():
      # parallel layout
      hits=list(Path('artifacts/full_study').glob(f'run_{tag}/**/arm_values.csv'))
      if not hits:
        print('MISSING', tag); continue
      p=hits[0]
    df=pd.read_csv(p)
    # expect columns method, seed, greedy or similar — probe schema
    print('loaded', p, 'cols', list(df.columns)[:12], 'n', len(df))
    rows.append((ds,g,df))
print('lean load done', len(rows))
" 2>&1 | tee -a "$LOG"

echo "===== ABSPREAD LEAN ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
