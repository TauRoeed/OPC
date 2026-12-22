#!/bin/bash
# Multi-dataset Phase-1 confirmatory + hybrid_seq_f0.5 on Phase-0a passers.
# Usage:
#   ./run_multids_phase1_hybrid.sh                 # reads gamma_star from gates json
#   DATASETS="kuairec myket" GAMMA=0.5 ./run_multids_phase1_hybrid.sh
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/phase1_multids.log
GATES=$ROOT/phase0a_multids/phase0a_gates_by_dataset.json
mkdir -p "$ROOT/logs"

RSTAR_SPEC='s=1,m=4,psi=tanh'
METHODS=(opc nll nll_dr hybrid_seq_f0.5)
SEEDS=(310 311 312 313 314 315 316 317 318 319)

COMMON=(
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
  --methods "${METHODS[@]}"
  --policy-transform linear
  --num-gpus 4
  --max-workers 2
  --min-workers 1
  --skip-completed
  --stage confirmatory
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --residual-spec "$RSTAR_SPEC"
  --seeds "${SEEDS[@]}"
)

# Resolve datasets + gamma*
if [[ -n "${DATASETS:-}" ]]; then
  read -r -a DS_LIST <<< "$DATASETS"
  GAMMA_DEFAULT="${GAMMA:-0.5}"
  declare -A GAMMA_MAP=()
  for ds in "${DS_LIST[@]}"; do GAMMA_MAP[$ds]=$GAMMA_DEFAULT; done
else
  if [[ ! -f "$GATES" ]]; then
    echo "Missing $GATES — run Phase-0a + analyze first" >&2
    exit 1
  fi
  mapfile -t DS_LIST < <(docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu -c "
import json
g=json.load(open('$GATES'))
for ds in g.get('passers',[]):
  print(ds)
")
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
fi

if [[ ${#DS_LIST[@]} -eq 0 ]]; then
  echo "No passer datasets — abort Phase-1" | tee -a "$LOG"
  exit 1
fi

{
  echo "===== PHASE1 MULTI-DS $(date -Iseconds) ====="
  echo "datasets: ${DS_LIST[*]}"
  for ds in "${DS_LIST[@]}"; do echo "  $ds gamma*=${GAMMA_MAP[$ds]}"; done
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
    sleep 60
  done
}

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

wait_gpus 35000

for ds in "${DS_LIST[@]}"; do
  gstar="${GAMMA_MAP[$ds]}"
  # γ=0 baseline (no residual)
  run_arm "nlres_p1_${ds}_rstar_g0" \
    --datasets "$ds" \
    --residual-kind none \
    --residual-gamma 0
  # γ*
  run_arm "nlres_p1_${ds}_rstar_g${gstar}" \
    --datasets "$ds" \
    --residual-kind rstar \
    --residual-gamma "$gstar"
done

echo "===== PHASE1 MULTI-DS ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
