#!/bin/bash
# SoftAND class oracles: V*_class (value) and V_KL (likelihood) for affine-bilinear.
# Also V* via greedy of true q is already in recoverability; here we get class bounds.
# Usage: GPU_IDS=0 bash run_softand_class_oracles.sh
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
OUT=$ROOT/softand_class_oracles
LOGDIR=$ROOT/logs
mkdir -p "$OUT" "$LOGDIR"
LOG=$LOGDIR/softand_class_oracles.log
STATUS=$LOGDIR/softand_class_oracles.status
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
GPU_IDS="${GPU_IDS:-0}"

: > "$LOG"
echo "running=softand_oracles started=$(date -Iseconds) gpu=$GPU_IDS" > "$STATUS"
echo "===== SOFTAND CLASS ORACLES $(date -Iseconds) =====" | tee -a "$LOG"

run_one() {
  local bias="$1" gamma="$2" tag="$3"
  echo "--- bias=${bias} gamma=${gamma} tag=${tag} ---" | tee -a "$LOG"
  docker run --rm --gpus "device=${GPU_IDS}" --shm-size=32g \
    -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES=0 \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.class_oracles \
    --datasets ml --seeds 300 301 302 \
    --bias-configs "$bias" \
    --residual-kind softand --residual-spec "$SOFTAND_SPEC" --residual-gamma "$gamma" \
    --classes affine_bilinear --objectives likelihood value \
    --steps 5000 --fit-users 20000 \
    --out "$OUT/$tag" 2>&1 | tee -a "$LOG"
}

set +e
# bias=high (matches scaling ladders) and bias=none (clean control)
for g in 0 0.5 2; do
  run_one high "$g" "biashigh_g${g}"
  run_one none "$g" "biasnone_g${g}"
done
rc=0
set -e
echo "===== SOFTAND CLASS ORACLES END $(date -Iseconds) =====" | tee -a "$LOG"
echo "done_all=$(date -Iseconds) rc=$rc" > "$STATUS"
