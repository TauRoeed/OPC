#!/bin/bash
# R* → n=40 via seeds 320–339 (wave1 jobs cover 300–319)
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_n40_rstar_cpu.log
mkdir -p artifacts/full_study/misspec_experiment/logs
SEEDS=($(seq 320 339))
RSTAR_SPEC='s=1,m=4,psi=tanh'
COMMON=(
  --datasets ml --train-sizes 100000 --val-size 20000 --n-trials 20
  --policy-losses dr --opc-gradient direct --train-weights none --select-weights clip:10
  --learn-logit-scale --sampler random --lr-range 1e-4 2e-3 --epochs-range 5 30
  --bias-configs high --policy-transform linear --num-gpus 1 --max-workers 3 --min-workers 1
  --cpu-threads 4 --skip-completed --slim --emb-dir BPR/embeddings --out-dir artifacts/full_study
  --stage confirmatory --methods opc nll hybrid_seq_f0.5 --seeds "${SEEDS[@]}"
  --residual-spec "$RSTAR_SPEC"
)
run() {
  local g="$1" kind=rstar
  [[ "$g" == "0" ]] && kind=none
  echo "===== START rstar g=$g $(date -Iseconds) =====" | tee -a "$LOG"
  set +e
  docker run --rm --shm-size=128g \
    -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES= \
    -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e TORCH_NUM_THREADS=4 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --residual-kind "$kind" --residual-gamma "$g" \
    --run-tag "nlres_h1_rstar_f05_g${g}" 2>&1 | tee -a "$LOG"
  echo "===== END rstar g=$g rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
  set -e
}
echo "===== R* n40 CPU seeds 320-339 $(date -Iseconds) =====" | tee "$LOG"
run 0.25 & run 0.75 & wait || true
run 1 & run 2 & wait || true
run 0 & run 0.5 & wait || true
run 4 || true
echo "===== R* n40 DONE $(date -Iseconds) =====" | tee -a "$LOG"
