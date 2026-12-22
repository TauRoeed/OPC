#!/bin/bash
# Full-catalog kuairand/kuairec Phase-1 on CPU: opc/nll/hybrid + CausE-cap + BLOB-l10.
# emb=BPR/embeddings (FULL). No mlsize.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOG=$ROOT/logs/kuai_p1_FULL_cpu.log
STATUS=$ROOT/logs/kuai_p1_FULL_cpu.status
mkdir -p "$ROOT/logs"

RSTAR_SPEC='s=1,m=4,psi=tanh'
METHODS=(opc nll nll_dr hybrid_seq_f0.5 cause blob)
SEEDS=(310 311 312 313 314 315 316 317 318 319 320 321 322 323 324 325 326 327 328 329)

# 48 host CPUs / ~500Gi RAM: 4 workers × 8 threads, leave headroom for two concurrent ds jobs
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
  --num-gpus 1
  --max-workers 4
  --min-workers 1
  --cpu-threads 8
  --skip-completed
  --stage confirmatory
  --slim
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --residual-spec "$RSTAR_SPEC"
  --seeds "${SEEDS[@]}"
  --cause-family cap
  --cause-rhos 0
  --cause-lr-range 3e-4 3e-2
  --cause-epochs 30 100 300
  --cause-l2 0 1e-5 1e-3
  --cause-cf 0 1 10
  --cause-tie symmetric
  --cause-bias-inits base_rate
  --blob-families nq
  --blob-variants L10
  --blob-lr-range 3e-3 3e-1
  --blob-epochs 10 30 100 300 1000
  --blob-wa-m -1 1 3
  --blob-wb-m -6 -3 0
  --blob-kappa-s 0.1
)

echo "queued=$(date -Iseconds)" > "$STATUS"
{
  echo "===== FULL-EMB KUAI CPU QUEUE START $(date -Iseconds) ====="
  echo "emb=BPR/embeddings FULL  methods=${METHODS[*]}  seeds=310-329  workers=4×8threads"
  echo "CausE=cap/rho0 linear; BLOB=l10-nq (Phase-2 refs style). No DR-finetune."
} | tee "$LOG"

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=$tag started=$(date -Iseconds) device=cpu" > "$STATUS"
  set +e
  docker run --rm --shm-size=128g \
    -e CUDA_VISIBLE_DEVICES= \
    -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
    -e OPENBLAS_NUM_THREADS=8 -e TORCH_NUM_THREADS=8 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  if [[ $rc -ne 0 ]]; then
    echo "FAILED=$tag rc=$rc ended=$(date -Iseconds)" | tee -a "$STATUS"
    return $rc
  fi
  echo "last_ok=$tag ended=$(date -Iseconds)" > "$STATUS"
  return 0
}

# Run kuairand and kuairec γ=0 in parallel (two docker jobs), then γ=0.5
run_arm "nlres_p1_kuairand_full_rstar_g0" \
  --datasets kuairand --residual-kind none --residual-gamma 0 &
PID_A=$!
run_arm "nlres_p1_kuairec_full_rstar_g0" \
  --datasets kuairec --residual-kind none --residual-gamma 0 &
PID_B=$!
wait $PID_A; RA=$?
wait $PID_B; RB=$?
if [[ $RA -ne 0 || $RB -ne 0 ]]; then
  echo "FAILED gamma0 kuairand=$RA kuairec=$RB" | tee -a "$STATUS" "$LOG"
  exit 1
fi

run_arm "nlres_p1_kuairand_full_rstar_g0.5" \
  --datasets kuairand --residual-kind rstar --residual-gamma 0.5 &
PID_A=$!
run_arm "nlres_p1_kuairec_full_rstar_g0.5" \
  --datasets kuairec --residual-kind rstar --residual-gamma 0.5 &
PID_B=$!
wait $PID_A; RA=$?
wait $PID_B; RB=$?
if [[ $RA -ne 0 || $RB -ne 0 ]]; then
  echo "FAILED gamma0.5 kuairand=$RA kuairec=$RB" | tee -a "$STATUS" "$LOG"
  exit 1
fi

echo "===== FULL-EMB KUAI CPU ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "DONE=$(date -Iseconds)" > "$STATUS"
