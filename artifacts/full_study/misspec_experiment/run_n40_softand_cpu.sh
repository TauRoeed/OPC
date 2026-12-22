#!/bin/bash
# SoftAND* → n=40 via seeds 320–339 only (300–319 already done / in flight)
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_n40_softand_cpu.log
mkdir -p artifacts/full_study/misspec_experiment/logs
SEEDS=($(seq 320 339))
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
COMMON=(
  --datasets ml --train-sizes 100000 --val-size 20000 --n-trials 20
  --policy-losses dr --opc-gradient direct --train-weights none --select-weights clip:10
  --learn-logit-scale --sampler random --lr-range 1e-4 2e-3 --epochs-range 5 30
  --bias-configs high --policy-transform linear --num-gpus 1 --max-workers 3 --min-workers 1
  --cpu-threads 4 --skip-completed --slim --emb-dir BPR/embeddings --out-dir artifacts/full_study
  --stage confirmatory --methods opc nll hybrid_seq_f0.5 --seeds "${SEEDS[@]}"
)
echo "===== SoftAND n40 CPU seeds 320-339 $(date -Iseconds) =====" | tee "$LOG"
for g in 0 0.25 0.5 0.75 1 2 4 10 100; do
  kind=softand; [[ "$g" == "0" ]] && kind=none
  tag="nlres_h1_softand_g${g}"
  case "$g" in 0|0.5|100) tag="nlres_h1b_softand_g${g}" ;; esac
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  set +e
  docker run --rm --shm-size=128g \
    -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES= \
    -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e TORCH_NUM_THREADS=4 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --residual-kind "$kind" --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma "$g" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  echo "===== END $tag rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
  set -e
done
echo "===== SoftAND n40 DONE $(date -Iseconds) =====" | tee -a "$LOG"
