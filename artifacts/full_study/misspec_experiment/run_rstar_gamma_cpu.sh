#!/bin/bash
# R* hybrid extra γ on CPU (GPU busy with SoftAND h1b). Parallel waves.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_rstar_gamma_cpu.log
STATUS=artifacts/full_study/misspec_experiment/logs/hybrid_rstar_gamma_cpu.status
mkdir -p artifacts/full_study/misspec_experiment/logs

RSTAR_SPEC='s=1,m=4,psi=tanh'
SEEDS=(300 301 302 303 304 305 306 307 308 309 310 311 312 313 314 315 316 317 318 319)
METHODS=(opc nll hybrid_seq_f0.5)
# 48 CPUs: two parallel arms × 4 workers × 6 threads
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
  --num-gpus 1
  --max-workers 4
  --min-workers 1
  --cpu-threads 6
  --skip-completed
  --slim
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --stage confirmatory
  --methods "${METHODS[@]}"
  --seeds "${SEEDS[@]}"
  --residual-kind rstar
  --residual-spec "$RSTAR_SPEC"
)

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=$tag started=$(date -Iseconds) device=cpu" > "$STATUS"
  set +e
  docker run --rm --shm-size=128g \
    -e CUDA_VISIBLE_DEVICES= \
    -e NVIDIA_VISIBLE_DEVICES= \
    -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 \
    -e OPENBLAS_NUM_THREADS=6 -e TORCH_NUM_THREADS=6 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

{
  echo "===== R* GAMMA CPU QUEUE $(date -Iseconds) ====="
  echo "γ ∈ {0.25,0.75,1,2,4}  seeds 300-319  2 parallel × 4 workers"
} | tee "$LOG"
echo "queued=$(date -Iseconds)" > "$STATUS"

# Wave 1
run_arm "nlres_h1_rstar_f05_g0.25" --residual-gamma 0.25 &
PID1=$!
run_arm "nlres_h1_rstar_f05_g0.75" --residual-gamma 0.75 &
PID2=$!
wait $PID1; R1=$?
wait $PID2; R2=$?
echo "wave1 rc: g0.25=$R1 g0.75=$R2" | tee -a "$LOG"

# Wave 2
run_arm "nlres_h1_rstar_f05_g1" --residual-gamma 1 &
PID1=$!
run_arm "nlres_h1_rstar_f05_g2" --residual-gamma 2 &
PID2=$!
wait $PID1; R1=$?
wait $PID2; R2=$?
echo "wave2 rc: g1=$R1 g2=$R2" | tee -a "$LOG"

# Wave 3
run_arm "nlres_h1_rstar_f05_g4" --residual-gamma 4 || true

echo "===== R* GAMMA CPU DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done=$(date -Iseconds)" > "$STATUS"

docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_hybrid_by_cell.py \
  2>&1 | tee -a "$LOG" || true
