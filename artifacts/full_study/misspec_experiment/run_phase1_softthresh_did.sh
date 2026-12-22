#!/bin/bash
# Phase-1 SoftThresh DiD (+ SoftAND γ={0.25,0.75} backfill).
# Seeds 310–319 · bias high · γ ∈ {0, 0.25, 0.5, 0.75}
# γ=0 reuses nlres_p1_softand_g0 (residual stripped → identical world).
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/phase1_softthresh_did.log
mkdir -p artifacts/full_study/misspec_experiment/logs

COMMON=(
  --datasets ml
  --seeds 310 311 312 313 314 315 316 317 318 319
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
  --methods opc nll nll_dr dm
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
)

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

analyze() {
  local out="$1"; shift
  local gstar="$1"; shift
  echo "===== ANALYZE $out gamma*=$gstar $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
    artifacts/full_study/misspec_experiment/analyze_phase1_did.py \
    --tags "$@" --gamma-star "$gstar" --out "$out" \
    2>&1 | tee -a "$LOG"
}

wait_gpus() {
  local need_mib="${1:-35000}"
  echo "Waiting for >= ${need_mib} MiB free on at least 2 GPUs..." | tee -a "$LOG"
  while true; do
    local ok
    ok=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
      | awk -v need="$need_mib" '$1+0 >= need {c++} END {print c+0}')
    if [[ "$ok" -ge 2 ]]; then
      echo "GPUs ready ($(date -Iseconds)); free-counts>=need: $ok" | tee -a "$LOG"
      nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv | tee -a "$LOG"
      return 0
    fi
    sleep 120
  done
}

{
  echo "===== PHASE1 SoftThresh + SoftAND backfill QUEUE $(date -Iseconds) ====="
  echo "SoftAND: add γ∈{0.25,0.75} (reuse g0,g0.5)"
  echo "SoftThresh τ∈{1,1.5,2} · s_th=0.25 · γ∈{0.25,0.5,0.75} · high · seeds 310-319"
  echo "γ=0 baseline tag: nlres_p1_softand_g0"
} | tee -a "$LOG"

wait_gpus 35000

# --- SoftAND backfill ---
run_arm nlres_p1_softand_g0.25 \
  --residual-kind softand \
  --residual-spec m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2 \
  --residual-gamma 0.25

run_arm nlres_p1_softand_g0.75 \
  --residual-kind softand \
  --residual-spec m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2 \
  --residual-gamma 0.75

analyze artifacts/full_study/misspec_experiment/phase1_softand_did 0.5 \
  nlres_p1_softand_g0 nlres_p1_softand_g0.25 nlres_p1_softand_g0.5 nlres_p1_softand_g0.75

# --- SoftThresh τ=1 ---
for g in 0.25 0.5 0.75; do
  run_arm "nlres_p1_st1_g${g}" \
    --residual-kind softthresh \
    --residual-spec m=4,tau=1,s_th=0.25,proj_tag=default,norm=v2 \
    --residual-gamma "$g"
done
analyze artifacts/full_study/misspec_experiment/phase1_st1_did 0.5 \
  nlres_p1_softand_g0 nlres_p1_st1_g0.25 nlres_p1_st1_g0.5 nlres_p1_st1_g0.75

# --- SoftThresh τ=1.5 ---
for g in 0.25 0.5 0.75; do
  run_arm "nlres_p1_st15_g${g}" \
    --residual-kind softthresh \
    --residual-spec m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2 \
    --residual-gamma "$g"
done
analyze artifacts/full_study/misspec_experiment/phase1_st15_did 0.5 \
  nlres_p1_softand_g0 nlres_p1_st15_g0.25 nlres_p1_st15_g0.5 nlres_p1_st15_g0.75

# --- SoftThresh τ=2 ---
for g in 0.25 0.5 0.75; do
  run_arm "nlres_p1_st2_g${g}" \
    --residual-kind softthresh \
    --residual-spec m=4,tau=2,s_th=0.25,proj_tag=default,norm=v2 \
    --residual-gamma "$g"
done
# Phase-0a locked γ*=0.25 for τ=2; also report γ*=0.5 for apples-to-apples.
analyze artifacts/full_study/misspec_experiment/phase1_st2_did 0.25 \
  nlres_p1_softand_g0 nlres_p1_st2_g0.25 nlres_p1_st2_g0.5 nlres_p1_st2_g0.75
analyze artifacts/full_study/misspec_experiment/phase1_st2_did_g0.5 0.5 \
  nlres_p1_softand_g0 nlres_p1_st2_g0.25 nlres_p1_st2_g0.5 nlres_p1_st2_g0.75

echo "===== PHASE1 SoftThresh + SoftAND backfill ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
