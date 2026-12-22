#!/bin/bash
# Phase-2 sensitivities (PROTOCOL_LOCKED §3 / draft: 5 seeds, γ*).
# harmonic gets γ∈{0,0.5} so DiD is available; oracle + IPS at γ* only.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/phase2_sens.log
mkdir -p artifacts/full_study/misspec_experiment/logs

SEEDS=(300 301 302 303 304)
BASE=(
  --datasets ml
  --seeds "${SEEDS[@]}"
  --train-sizes 100000
  --val-size 20000
  --n-trials 20
  --opc-gradient direct
  --select-weights clip:10
  --learn-logit-scale
  --sampler random
  --lr-range 1e-4 2e-3
  --epochs-range 5 30
  --bias-configs high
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
  --residual-kind rstar
  --residual-spec s=1,m=4,psi=tanh
)

run() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${BASE[@]}" --run-tag "$tag" "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

# 1) harmonic:0.1 vs raw — identifying arms, DiD-capable
for g in 0 0.5; do
  run "nlres_p2sens_harm_g${g}" \
    --methods opc nll \
    --policy-losses dr \
    --train-weights harmonic:0.1 \
    --residual-gamma "$g"
done

# 2) oracle-q̂ OPC at γ*
run nlres_p2sens_oracle_g0.5 \
  --methods opc \
  --policy-losses dr \
  --train-weights none \
  --reward-model oracle \
  --residual-gamma 0.5

# 3) IPS (q̂=0) OPC at γ*
run nlres_p2sens_ips_g0.5 \
  --methods opc \
  --policy-losses ipw \
  --train-weights none \
  --residual-gamma 0.5

echo "===== PHASE2 SENS ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
