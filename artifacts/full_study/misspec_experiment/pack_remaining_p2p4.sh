#!/bin/bash
# Fill free GPU slots (≤2 dockers/GPU, mem.used < 60GiB) with remaining P2–P4 cells.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/pack_remaining_p2p4.log
STATUS=$LOGDIR/pack_remaining_p2p4.status

ST='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
SA='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
SEEDS='300 301 302 303 304 305 306 307 308 309'
METHODS_CORE='nll opc hybrid_seq_f0.5'
METHODS_HYB='nll opc hybrid_seq_f0.25 hybrid_seq_f0.5 hybrid_seq_f0.75 hybrid_seq_adapt'

# tag|kind|spec|gamma|bias|bkt|sizes|methods|stage
QUEUE=(
  "scale_geom_st15_vector50_g0|softthresh|$ST|0|none/none/high|0.5|6250 12500 25000|$METHODS_CORE|development"
  "scale_geom_st15_vector50_g2|softthresh|$ST|2|none/none/high|0.5|6250 12500 25000|$METHODS_CORE|development"
  "scale_bias_st15_g0.5_group85|softthresh|$ST|0.5|none/high/none|0.85|12500 100000|$METHODS_CORE|development"
  "scale_bias_st15_g0.5_vector85|softthresh|$ST|0.5|none/none/high|0.85|12500 100000|$METHODS_CORE|development"
  "scale_sm_softand_hyb_g0|softand|$SA|0|high||6250 25000 100000|$METHODS_HYB|development"
)

is_done() {
  local tag="$1"
  [[ -f "$LOGDIR/scaling_${tag}.status" ]] && grep -q 'done_all=' "$LOGDIR/scaling_${tag}.status"
}

is_running() {
  local tag="$1"
  for id in $(docker ps -q); do
    cmd=$(docker inspect --format '{{json .Config.Cmd}}' "$id")
    echo "$cmd" | grep -q "\"$tag\"" && return 0
  done
  return 1
}

gpu_slot_count() {
  local g="$1" n=0
  for id in $(docker ps -q); do
    vis=$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$id" | awk -F= '/^NVIDIA_VISIBLE_DEVICES=/{print $2}')
    [[ "$vis" == "$g" ]] && n=$((n+1))
  done
  echo "$n"
}

gpu_mem() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '
}

host_ok() {
  # refuse new launches if host is stressed (avoid OOM / thrash)
  local load avail
  load=$(awk '{print int($1)}' /proc/loadavg)
  avail=$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo)  # MiB
  # 48 CPUs: keep 1-min load under ~36; need ≥80GiB free RAM
  if [[ "$load" -ge 36 ]]; then
    echo "$(date -Iseconds) host_ok=no load=$load" >> "$LOG"
    return 1
  fi
  if [[ "$avail" -lt 80000 ]]; then
    echo "$(date -Iseconds) host_ok=no avail_mib=$avail" >> "$LOG"
    return 1
  fi
  return 0
}

pick_gpu() {
  # hard cap: ≤2 dockers/GPU and VRAM < 40GiB (of ~98GiB)
  local best="" bestn=99
  for g in 0 1 2 3; do
    local n mem
    n=$(gpu_slot_count "$g")
    mem=$(gpu_mem "$g")
    if [[ "$n" -lt 2 && "$mem" -lt 40000 && "$n" -lt "$bestn" ]]; then
      best=$g; bestn=$n
    fi
  done
  echo "$best"
}

launch_tag() {
  local entry="$1" gpu="$2"
  IFS='|' read -r tag kind spec gamma bias bkt sizes methods stage <<<"$entry"
  echo "$(date -Iseconds) LAUNCH gpu=$gpu tag=$tag" | tee -a "$LOG"
  nohup env \
    GPU_IDS="$gpu" RUN_TAG="$tag" WORKERS=2 \
    METHODS="$methods" SEEDS="$SEEDS" SIZES="$sizes" \
    RESIDUAL_KIND="$kind" RESIDUAL_SPEC="$spec" RESIDUAL_GAMMA="$gamma" \
    BIAS_CONFIGS="$bias" BIAS_KEPT_TARGET="$bkt" STAGE="$stage" \
    bash "$ROOT/run_one_scaling_cell.sh" \
    > "$LOGDIR/scaling_${tag}.nohup" 2>&1 &
  sleep 5
}

: > "$LOG"
echo "running=pack_remaining started=$(date -Iseconds)" > "$STATUS"
echo "===== PACK REMAINING START $(date -Iseconds) =====" | tee -a "$LOG"

while true; do
  pending=0
  for entry in "${QUEUE[@]}"; do
    IFS='|' read -r tag _ <<<"$entry"
    if is_done "$tag" || is_running "$tag"; then
      continue
    fi
    pending=$((pending+1))
    if ! host_ok; then
      break
    fi
    gpu=$(pick_gpu)
    if [[ -z "$gpu" ]]; then
      break
    fi
    launch_tag "$entry" "$gpu"
  done

  # exit when all done
  left=0
  for entry in "${QUEUE[@]}"; do
    IFS='|' read -r tag _ <<<"$entry"
    is_done "$tag" || left=$((left+1))
  done
  if [[ "$left" -eq 0 ]]; then
    echo "===== PACK REMAINING DONE $(date -Iseconds) =====" | tee -a "$LOG"
    echo "done_all=$(date -Iseconds)" > "$STATUS"
    exit 0
  fi
  echo "$(date -Iseconds) waiting left=$left" | tee -a "$LOG"
  sleep 90
done
