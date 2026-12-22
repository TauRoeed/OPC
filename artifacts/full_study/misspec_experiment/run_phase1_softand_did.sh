#!/bin/bash
# Phase-1 confirmatory linear DiD for SoftAND* lock (misspec-latent-alt-v1.0).
# Seeds 310–319 · bias high · γ ∈ {0, 0.5} · OPC/DR vs NLL (+ NLL-DR, DM kill arms).
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/phase1_softand_did.log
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
  --residual-kind softand
  --residual-spec m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2
)

run_g() {
  local g="$1"
  local tag="nlres_p1_softand_g${g}"
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --residual-gamma "$g" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

# Wait until GPUs have enough free memory (vLLM often occupies the box).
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
  echo "===== PHASE1 SoftAND* QUEUE $(date -Iseconds) ====="
  echo "lock: softand c=1 gate_s=0.25 · high · gamma*=0.5 · seeds 310-319"
} | tee -a "$LOG"

wait_gpus 35000
run_g 0
run_g 0.5

echo "===== SoftAND Phase-1 arms done; analyzing $(date -Iseconds) =====" | tee -a "$LOG"
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase1_did.py \
  --tags nlres_p1_softand_g0 nlres_p1_softand_g0.5 \
  --gamma-star 0.5 \
  --out artifacts/full_study/misspec_experiment/phase1_softand_did \
  2>&1 | tee -a "$LOG"

# NC1 negative control at γ* (reuses γ=0 SoftAND baseline D(0) is wrong conceptually —
# protocol: D(0) from kind=none world. γ=0 strips residual_kind, so SoftAND g0 == none.
# NC1 DiD = D_nc1(γ*) - D_softand(0) with same seeds.)
echo "===== START nlres_p1_softand_nc1_g0.5 $(date -Iseconds) =====" | tee -a "$LOG"
docker run --rm --gpus all --shm-size=128g \
  -v /home/roee/git-repos/OPC:/app -w /app \
  opc:gpu -m training.run_full_study_parallel \
  "${COMMON[@]}" \
  --residual-kind nc1 \
  --residual-spec m=4,proj_tag=default,norm=v2,nc1_amp=0.5 \
  --residual-gamma 0.5 \
  --run-tag nlres_p1_softand_nc1_g0.5 \
  2>&1 | tee -a "$LOG"
echo "===== END nlres_p1_softand_nc1_g0.5 rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_phase1_did.py \
  --tags nlres_p1_softand_g0 nlres_p1_softand_nc1_g0.5 \
  --gamma-star 0.5 \
  --out artifacts/full_study/misspec_experiment/phase1_softand_nc1_did \
  2>&1 | tee -a "$LOG"

echo "===== PHASE1 SoftAND* ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
