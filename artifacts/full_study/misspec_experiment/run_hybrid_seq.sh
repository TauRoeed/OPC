#!/bin/bash
# H-seq hybrid: NLL→DR. Pilot lock f* on SoftAND seeds 100–102, then confirmatory.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_seq.log
mkdir -p artifacts/full_study/misspec_experiment/logs

COMMON=(
  --datasets ml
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
  --policy-transform linear
  --num-gpus 4
  --max-workers 2
  --min-workers 1
  --skip-completed
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
)

SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
RSTAR_SPEC='s=1,m=4,psi=tanh'
HYBRIDS=(hybrid_seq_f0.25 hybrid_seq_f0.5 hybrid_seq_f0.75)
BASES=(opc nll nll_dr)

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
    sleep 120
  done
}

{
  echo "===== HYBRID SEQ QUEUE $(date -Iseconds) ====="
  echo "H0a pilot SoftAND γ∈{0,100} seeds 100-102 · f∈{0.25,0.5,0.75}"
} | tee -a "$LOG"

wait_gpus 35000

# --- H0a pilot ---
for g in 0 100; do
  kind=softand; spec="$SOFTAND_SPEC"
  if [[ "$g" == "0" ]]; then kind=none; spec="$SOFTAND_SPEC"; fi
  run_arm "nlres_h0a_softand_g${g}" \
    --seeds 100 101 102 \
    --methods "${BASES[@]}" "${HYBRIDS[@]}" \
    --stage development \
    --residual-kind "$kind" \
    --residual-spec "$spec" \
    --residual-gamma "$g"
done

echo "===== LOCK f* $(date -Iseconds) =====" | tee -a "$LOG"
FSTAR=$(docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/lock_hybrid_frac.py \
  --tags nlres_h0a_softand_g0 nlres_h0a_softand_g100 \
  --out artifacts/full_study/misspec_experiment/hybrid_seq_lock.json \
  2>&1 | tee -a "$LOG" | awk '/^FSTAR=/{sub(/^FSTAR=/,""); print; exit}')
if [[ -z "${FSTAR}" ]]; then
  echo "ERROR: could not lock f*" | tee -a "$LOG"
  exit 1
fi
echo "Locked f*=${FSTAR}" | tee -a "$LOG"
HYBRID_LOCKED="hybrid_seq_f${FSTAR}"

# --- H1 confirmatory SoftAND ---
for g in 0 0.5 100; do
  kind=softand; spec="$SOFTAND_SPEC"
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1_softand_g${g}" \
    --seeds 310 311 312 313 314 315 316 317 318 319 \
    --methods opc nll nll_dr "${HYBRID_LOCKED}" \
    --stage confirmatory \
    --residual-kind "$kind" \
    --residual-spec "$spec" \
    --residual-gamma "$g"
done

# --- H1 confirmatory R* ---
for g in 0 0.5; do
  kind=rstar; spec="$RSTAR_SPEC"
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1_rstar_g${g}" \
    --seeds 300 301 302 303 304 305 306 307 308 309 \
    --methods opc nll nll_dr "${HYBRID_LOCKED}" \
    --stage confirmatory \
    --residual-kind "$kind" \
    --residual-spec "$spec" \
    --residual-gamma "$g"
done

echo "===== ANALYZE H1 $(date -Iseconds) =====" | tee -a "$LOG"
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_hybrid_seq.py \
  --softand-tags nlres_h1_softand_g0 nlres_h1_softand_g0.5 nlres_h1_softand_g100 \
  --rstar-tags nlres_h1_rstar_g0 nlres_h1_rstar_g0.5 \
  --hybrid "${HYBRID_LOCKED}" \
  --out artifacts/full_study/misspec_experiment/hybrid_seq_h1 \
  2>&1 | tee -a "$LOG"

echo "===== HYBRID SEQ ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
