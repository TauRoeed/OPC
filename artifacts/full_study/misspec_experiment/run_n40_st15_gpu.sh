#!/bin/bash
# SoftThresh τ1.5 → n=40 (seeds 300–339) on GPU 3
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_n40_st15.log
mkdir -p artifacts/full_study/misspec_experiment/logs
SEEDS=($(seq 300 339))
ST15_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
COMMON=(
  --datasets ml --train-sizes 100000 --val-size 20000 --n-trials 20
  --policy-losses dr --opc-gradient direct --train-weights none --select-weights clip:10
  --learn-logit-scale --sampler random --lr-range 1e-4 2e-3 --epochs-range 5 30
  --bias-configs high --policy-transform linear --num-gpus 1 --max-workers 2 --min-workers 1
  --skip-completed --slim --require-cuda --emb-dir BPR/embeddings --out-dir artifacts/full_study
  --stage confirmatory --methods opc nll hybrid_seq_f0.5 --seeds "${SEEDS[@]}"
)
echo "===== SoftThresh n40 GPU3 $(date -Iseconds) =====" | tee "$LOG"
for g in 0 0.25 0.5 0.75 1 2 4 10 100; do
  kind=softthresh; [[ "$g" == "0" ]] && kind=none
  echo "===== START st15 g=$g $(date -Iseconds) =====" | tee -a "$LOG"
  set +e
  docker run --rm --gpus all --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES=3 -e CUDA_VISIBLE_DEVICES=3 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --residual-kind "$kind" --residual-spec "$ST15_SPEC" \
    --residual-gamma "$g" --run-tag "nlres_h1_st15_g${g}" 2>&1 | tee -a "$LOG"
  echo "===== END st15 g=$g rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
  set -e
done
echo "===== SoftThresh n40 DONE $(date -Iseconds) =====" | tee -a "$LOG"
