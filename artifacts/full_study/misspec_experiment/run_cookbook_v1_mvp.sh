#!/bin/bash
# Cookbook v1 MVP capacity widens (mlp64) for LOCK cells that need ladder scoring.
# SoftAND γ=2 lin+mlp64 already done (cookbook_f4_*). This fills the rest of the
# Gemini 8-cell span with matched {nll,opc,dm} at mlp64.
#
# Wall-time (4× RTX PRO 6000, n_trials=20, N=100k):
#   Fresh tag ~4–6 h (10 seeds, 4 workers). With --skip-completed, cached seeds minutes.
#   5 tags sequential ≈ 20–30 h fresh; often much less if prior nlres_cap overlaps via skip.
#
# Usage:
#   GPU_IDS=0,1,2,3 bash artifacts/full_study/misspec_experiment/run_cookbook_v1_mvp.sh
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/cookbook_v1_mvp.log

GPU_IDS="${GPU_IDS:-0,1,2,3}"
# Count GPUs for workers
IFS=',' read -ra _GARR <<< "$GPU_IDS"
NGPU=${#_GARR[@]}
NWORK="${NWORK:-$NGPU}"

SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
RSTAR_SPEC='s=1,m=4,psi=tanh,proj_tag=default,norm=v2'
ST_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'

F_SEEDS=(320 321 322 323 324 325 326 327 328 329)
N_SEEDS_310=(310 311 312 313 314 315 316 317 318 319)
N_SEEDS_300=(300 301 302 303 304 305 306 307 308 309)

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
  --skip-completed
  --slim
  --require-cuda
  --stage confirmatory
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --methods nll opc dm
  --policy-transform linear+mlp
  --mlp-hidden 64
  --num-gpus "$NGPU"
  --max-workers "$NWORK"
  --min-workers 1
)

run_tag() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=64g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" --run-tag "$tag" "$@" 2>&1 | tee -a "$LOG"
  echo "===== END $tag rc=${PIPESTATUS[0]} $(date -Iseconds) =====" | tee -a "$LOG"
}

{
  echo "===== COOKBOOK V1 MVP $(date -Iseconds) GPUs=$GPU_IDS workers=$NWORK ====="

  # W0_midN / over-widen guard sibling: γ=0 well-spec, bias=none
  run_tag cookbook_v1_g0_none_mlp64 \
    --seeds "${F_SEEDS[@]}" \
    --bias-configs none \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 0

  # Rstar_persist: OPC-favoring, capacity-resistant check
  run_tag cookbook_v1_rstar_g1_none_mlp64 \
    --seeds "${F_SEEDS[@]}" \
    --bias-configs none \
    --residual-kind rstar \
    --residual-spec "$RSTAR_SPEC" \
    --residual-gamma 1.0

  # SA_null: SoftAND γ=0.5 bias=none
  run_tag cookbook_v1_softand_g05_none_mlp64 \
    --seeds "${F_SEEDS[@]}" \
    --bias-configs none \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 0.5

  # Noise_high: N1 γ=0 bias=high
  run_tag cookbook_v1_g0_high_mlp64 \
    --seeds "${N_SEEDS_310[@]}" \
    --bias-configs high \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 0

  # Rstar_high + ST_lowESS siblings
  run_tag cookbook_v1_rstar_g05_high_mlp64 \
    --seeds "${N_SEEDS_300[@]}" \
    --bias-configs high \
    --residual-kind rstar \
    --residual-spec "$RSTAR_SPEC" \
    --residual-gamma 0.5

  run_tag cookbook_v1_st_g05_high_mlp64 \
    --seeds "${N_SEEDS_310[@]}" \
    --bias-configs high \
    --residual-kind softthresh \
    --residual-spec "$ST_SPEC" \
    --residual-gamma 0.5

  # Optional SoftAND γ=2 mlp256 (protocol: mlp256 only SoftAND + one R*)
  run_tag cookbook_v1_softand_g2_high_mlp256 \
    --seeds "${N_SEEDS_300[@]}" \
    --bias-configs high \
    --residual-kind softand \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma 2 \
    --mlp-hidden 256

  echo "===== COOKBOOK V1 MVP DONE $(date -Iseconds) ====="
} >>"$LOG" 2>&1
