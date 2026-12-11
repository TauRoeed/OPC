#!/bin/bash
# Paper A (audit γ=0) + Paper B (SoftThresh↔R* matched B) with nll/opc/dm.
# SoftAND-geometry remains NO-GO; do not expand SoftAND γ zoo.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"

SEEDS=(320 321 322 323 324 325 326 327 328 329)
RSTAR_SPEC='s=1,m=4,psi=tanh,proj_tag=default,norm=v2'
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
ST_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'

run_cell() {
  local gpu="$1" tag="$2" kind="$3" spec="$4" gamma="$5"
  shift 5
  local sizes=("$@")
  local LOG=$LOGDIR/scaling_${tag}.log
  local STATUS=$LOGDIR/scaling_${tag}.status
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
  if [[ "${used:-0}" -gt 800 ]]; then
    echo "ABORT: GPU${gpu} busy (${used}MiB) tag=$tag" | tee -a "$LOG"
    return 1
  fi
  : > "$LOG"
  echo "running=${tag} started=$(date -Iseconds) gpu=$gpu" > "$STATUS"
  set +e
  docker run --rm --gpus "device=${gpu}" --shm-size=128g \
    -e NVIDIA_VISIBLE_DEVICES="$gpu" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    --datasets ml --train-sizes "${sizes[@]}" --val-size 20000 \
    --shared-regression-size 50000 --nested-train-prefixes \
    --reward-data train --crossfit-folds 5 --n-trials 60 \
    --lr-range 1e-4 2e-3 --epochs-range 5 30 \
    --policy-losses dr --opc-gradient direct \
    --train-weights none --select-weights clip:10 --learn-logit-scale \
    --sampler random --skip-completed --slim --require-cuda \
    --stage development --emb-dir BPR/embeddings --out-dir artifacts/full_study \
    --methods nll opc dm --seeds "${SEEDS[@]}" \
    --num-gpus 1 --max-workers 2 --min-workers 1 \
    --policy-transform linear --bias-configs none \
    --residual-kind "$kind" --residual-spec "$spec" --residual-gamma "$gamma" \
    --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "done_all=$(date -Iseconds) rc=$rc" > "$STATUS"
  return "$rc"
}

echo "===== PAPER A+B QUEUE $(date -Iseconds) =====" | tee "$LOGDIR/paper_ab_queue.log"

# Paper A: clean γ=0 audit (SoftAND γ=0 ≡ residual channel off)
echo "START paperA GPU0" | tee -a "$LOGDIR/paper_ab_queue.log"
run_cell 0 "audit_g0_biasnone_nll_opc_dm" softand "$SOFTAND_SPEC" 0.0 \
  6250 25000 100000
echo "DONE paperA rc=$?" | tee -a "$LOGDIR/paper_ab_queue.log"

# Paper B: SoftThresh γ=0.5 (B≈7.54) 
echo "START paperB SoftThresh GPU1" | tee -a "$LOGDIR/paper_ab_queue.log"
run_cell 1 "struct_st15_g0.5_biasnone_nll_opc_dm" softthresh "$ST_SPEC" 0.5 \
  100000
echo "DONE paperB SoftThresh rc=$?" | tee -a "$LOGDIR/paper_ab_queue.log"

# Paper B partner: R* γ=1.0 (B≈7.40)
echo "START paperB R* GPU3" | tee -a "$LOGDIR/paper_ab_queue.log"
run_cell 3 "struct_rstar_v2_g1.0_biasnone_nll_opc_dm" rstar "$RSTAR_SPEC" 1.0 \
  100000
echo "DONE paperB R* rc=$?" | tee -a "$LOGDIR/paper_ab_queue.log"

# DM backfill on mid matched pair (same run tags / seeds as mid DiD)
echo "START DM backfill mid SoftAND GPU0" | tee -a "$LOGDIR/paper_ab_queue.log"
run_cell 0 "nov_geom_softand_g0.5_biasnone" softand "$SOFTAND_SPEC" 0.5 \
  100000 || true
echo "START DM backfill mid R* GPU0" | tee -a "$LOGDIR/paper_ab_queue.log"
run_cell 0 "nov_geom_rstar_v2_g0.75_biasnone" rstar "$RSTAR_SPEC" 0.75 \
  100000 || true

echo "===== PAPER A+B QUEUE DONE $(date -Iseconds) =====" | tee -a "$LOGDIR/paper_ab_queue.log"
