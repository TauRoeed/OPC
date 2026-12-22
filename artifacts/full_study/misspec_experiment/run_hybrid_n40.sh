#!/bin/bash
# Extend SoftThresh / SoftAND / R* hybrid γ-grids to n=40 (seeds 300–339).
# skip-completed → only missing seeds run. GPU SoftThresh+SoftAND; CPU R*.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_n40.log
mkdir -p artifacts/full_study/misspec_experiment/logs

SEEDS=($(seq 300 339))
METHODS=(opc nll hybrid_seq_f0.5)
RSTAR_SPEC='s=1,m=4,psi=tanh'
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
ST15_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
LATENT_GAMMAS=(0 0.25 0.5 0.75 1 2 4 10 100)
RSTAR_GAMMAS=(0 0.25 0.5 0.75 1 2 4)

BASE=(
  --datasets ml --train-sizes 100000 --val-size 20000 --n-trials 20
  --policy-losses dr --opc-gradient direct --train-weights none --select-weights clip:10
  --learn-logit-scale --sampler random --lr-range 1e-4 2e-3 --epochs-range 5 30
  --bias-configs high --policy-transform linear --skip-completed --slim
  --emb-dir BPR/embeddings --out-dir artifacts/full_study --stage confirmatory
  --methods "${METHODS[@]}" --seeds "${SEEDS[@]}"
)

run_gpu() {
  local tag="$1"; shift
  echo "===== GPU START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-3}" \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${BASE[@]}" --num-gpus 1 --max-workers 2 --min-workers 1 --require-cuda \
    "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  echo "===== GPU END $tag rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

run_cpu() {
  local tag="$1"; shift
  echo "===== CPU START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --shm-size=128g \
    -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES= \
    -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
    -e OPENBLAS_NUM_THREADS=4 -e TORCH_NUM_THREADS=4 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${BASE[@]}" --num-gpus 1 --max-workers 3 --min-workers 1 --cpu-threads 4 \
    "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  echo "===== CPU END $tag rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

{
  echo "===== HYBRID n=40 QUEUE $(date -Iseconds) ====="
  echo "seeds ${SEEDS[*]}"
} | tee -a "$LOG"

# --- SoftThresh on free GPU ---
for g in "${LATENT_GAMMAS[@]}"; do
  kind=softthresh
  [[ "$g" == "0" ]] && kind=none
  run_gpu "nlres_h1_st15_g${g}" \
    --residual-kind "$kind" --residual-spec "$ST15_SPEC" --residual-gamma "$g" || true
done

# --- SoftAND (h1 mid + h1b seed-extend cells) ---
for g in "${LATENT_GAMMAS[@]}"; do
  kind=softand
  [[ "$g" == "0" ]] && kind=none
  tag="nlres_h1_softand_g${g}"
  case "$g" in 0|0.5|100) tag="nlres_h1b_softand_g${g}" ;; esac
  run_gpu "$tag" \
    --residual-kind "$kind" --residual-spec "$SOFTAND_SPEC" --residual-gamma "$g" || true
done

# --- R* on CPU (wave pairs) ---
run_pair() {
  local g1="$1" g2="$2"
  run_cpu "nlres_h1_rstar_f05_g${g1}" --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma "$g1" &
  local p1=$!
  run_cpu "nlres_h1_rstar_f05_g${g2}" --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma "$g2" &
  local p2=$!
  wait $p1; wait $p2
}
run_pair 0.25 0.75 || true
run_pair 1 2 || true
run_cpu "nlres_h1_rstar_f05_g0" --residual-kind none --residual-spec "$RSTAR_SPEC" --residual-gamma 0 || true
run_cpu "nlres_h1_rstar_f05_g0.5" --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 0.5 || true
run_cpu "nlres_h1_rstar_f05_g4" --residual-kind rstar --residual-spec "$RSTAR_SPEC" --residual-gamma 4 || true

echo "===== HYBRID n=40 DONE $(date -Iseconds) =====" | tee -a "$LOG"
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/analyze_hybrid_by_cell.py 2>&1 | tee -a "$LOG" || true
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
  artifacts/full_study/misspec_experiment/run_softand_mid_ci.py 2>&1 | tee -a "$LOG" || true
