#!/bin/bash
# Full hybrid_seq grid: {f0.25,f0.5,f0.75,adapt} × {R*,SoftAND*,SoftThresh} × datasets × γ
# Uses skip-completed. GPU worker(s) + optional CPU workers via GRID_DEVICE=gpu|cpu.
set -euo pipefail
cd /home/roee/git-repos/OPC
ROOT=artifacts/full_study/misspec_experiment
LOGDIR=$ROOT/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/full_hybrid_grid_${GRID_DEVICE:-gpu}${WORKER_ID:+_w${WORKER_ID}}.log
QUEUE=$LOGDIR/full_hybrid_grid_queue.txt
STATUS=$LOGDIR/full_hybrid_grid.status

SEEDS=($(seq 300 339))
METHODS=(opc nll hybrid_seq_f0.25 hybrid_seq_f0.5 hybrid_seq_f0.75 hybrid_seq_adapt)
GAMMAS=(0 0.25 0.5 0.75 1 2 4 10 100)
# anime also historically used γ*=0.6
ANIME_EXTRA_GAMMAS=(0.6)

RSTAR_SPEC='s=1,m=4,psi=tanh'
SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
ST15_SPEC='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2'
RSTAR_SPEC_KUAIREC_ML='s=1,m=4,psi=tanh,catalog_amp=0.75'
SOFTAND_SPEC_KUAIREC_ML='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2,catalog_amp=0.75'
ST15_SPEC_KUAIREC_ML='m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2,catalog_amp=0.75'

GRID_DEVICE="${GRID_DEVICE:-gpu}"
# Pin away from GPU2 (reserved for scaling laws). Override explicitly if needed.
GPU_IDS="${GPU_IDS:-3}"
N_GPUS=$(awk -F',' '{print NF}' <<<"$GPU_IDS")
# Optional slot id so parallel workers don't clobber the same log/progress append stream.
WORKER_ID="${WORKER_ID:-}"
# Per-GPU max workers (2 is fine on 96GiB cards for ml; 1 for huge catalogs if needed)
GPU_MAX_WORKERS="${GPU_MAX_WORKERS:-2}"
CPU_MAX_WORKERS="${CPU_MAX_WORKERS:-3}"

COMMON_BASE=(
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
  --skip-completed
  --slim
  --stage confirmatory
  --out-dir artifacts/full_study
  --methods "${METHODS[@]}"
  --seeds "${SEEDS[@]}"
)

build_queue() {
  : > "$QUEUE"
  # priority: ml first (all misspec), then multi-ds full, then mlsize kuai
  emit_ds() {
    local dskey="$1" ds="$2" emb="$3" amp_tag="$4"
    local rstar softand st15
    if [[ "$amp_tag" == "075" ]]; then
      rstar=$RSTAR_SPEC_KUAIREC_ML; softand=$SOFTAND_SPEC_KUAIREC_ML; st15=$ST15_SPEC_KUAIREC_ML
    else
      rstar=$RSTAR_SPEC; softand=$SOFTAND_SPEC; st15=$ST15_SPEC
    fi
    local gs=("${GAMMAS[@]}")
    if [[ "$ds" == "anime" ]]; then
      gs=("${GAMMAS[@]}" "${ANIME_EXTRA_GAMMAS[@]}")
    fi
    for kind in rstar softand softthresh; do
      local spec="$rstar" rk="$kind"
      [[ "$kind" == "softand" ]] && spec="$softand"
      [[ "$kind" == "softthresh" ]] && spec="$st15"
      for g in "${gs[@]}"; do
        local tag="nlres_grid_${dskey}_${kind}_g${g}"
        # reuse existing ml f0.5 tags where possible via dual emit? keep grid tags clean.
        echo "${tag}|${ds}|${emb}|${rk}|${spec}|${g}" >> "$QUEUE"
      done
    done
  }
  emit_ds ml ml BPR/embeddings 1
  emit_ds anime anime BPR/embeddings 1
  emit_ds myket myket BPR/embeddings 1
  emit_ds kuairand_full kuairand BPR/embeddings 1
  emit_ds kuairec_full kuairec BPR/embeddings 1
  emit_ds kuairand_ml kuairand BPR/embeddings_mlsize 1
  emit_ds kuairec_ml kuairec BPR/embeddings_mlsize 075
  local n
  n=$(wc -l < "$QUEUE")
  echo "queue_jobs=$n built=$(date -Iseconds)" | tee "$STATUS"
}

run_one() {
  local line="$1"
  IFS='|' read -r tag ds emb rk spec g <<<"$line"
  local kind="$rk"
  if [[ "$g" == "0" || "$g" == "0.0" ]]; then kind=none; fi
  echo "===== START $tag device=$GRID_DEVICE $(date -Iseconds) =====" | tee -a "$LOG"
  echo "running=$tag device=$GRID_DEVICE started=$(date -Iseconds)" > "$STATUS"
  set +e
  if [[ "$GRID_DEVICE" == "cpu" ]]; then
    docker run --rm --shm-size=128g \
      -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES= \
      -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
      -e OPENBLAS_NUM_THREADS=4 -e TORCH_NUM_THREADS=4 \
      -v /home/roee/git-repos/OPC:/app -w /app \
      opc:gpu -m training.run_full_study_parallel \
      "${COMMON_BASE[@]}" \
      --datasets "$ds" --emb-dir "$emb" \
      --num-gpus 1 --max-workers "$CPU_MAX_WORKERS" --min-workers 1 --cpu-threads 4 \
      --residual-kind "$kind" --residual-spec "$spec" --residual-gamma "$g" \
      --run-tag "$tag" 2>&1 | tee -a "$LOG"
  else
    docker run --rm --gpus all --shm-size=128g \
      -e NVIDIA_VISIBLE_DEVICES="$GPU_IDS" -e CUDA_VISIBLE_DEVICES="$GPU_IDS" \
      -v /home/roee/git-repos/OPC:/app -w /app \
      opc:gpu -m training.run_full_study_parallel \
      "${COMMON_BASE[@]}" \
      --datasets "$ds" --emb-dir "$emb" \
      --num-gpus "$N_GPUS" --max-workers "$GPU_MAX_WORKERS" --min-workers 1 --require-cuda \
      --residual-kind "$kind" --residual-spec "$spec" --residual-gamma "$g" \
      --run-tag "$tag" 2>&1 | tee -a "$LOG"
  fi
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return 0  # continue queue even on failure
}

# Claim next unclaimed line using flock on a progress file.
# Re-open QUEUE each iteration so external rebuilds / truncates cannot EOF the worker.
# Shared progress across all slots/devices (claim check already greps all progress_*.txt).
PROGRESS=$LOGDIR/full_hybrid_grid_progress_${GRID_DEVICE}${WORKER_ID:+_w${WORKER_ID}}.txt
claim_and_run() {
  local start_from="${START_FROM:-1}"
  local idle_rounds=0
  while true; do
    local claimed_any=0
    local idx=0
    while IFS= read -r line; do
      idx=$((idx + 1))
      [[ $idx -lt $start_from ]] && continue
      [[ -z "$line" ]] && continue
      local tag="${line%%|*}"
      local claimed=0
      {
        flock 9
        if grep -Rqx "$tag" "$LOGDIR" --include='full_hybrid_grid_progress_*.txt' 2>/dev/null; then
          claimed=1
        else
          echo "$tag" >> "$PROGRESS"
          claimed=0
        fi
      } 9>>"$LOGDIR/full_hybrid_grid.lock"
      [[ "$claimed" -eq 1 ]] && continue
      claimed_any=1
      idle_rounds=0
      run_one "$line" || true
      # After one job, re-scan from top so peers' claims are visible and QUEUE refreshes.
      break
    done < "$QUEUE"
    if [[ "$claimed_any" -eq 0 ]]; then
      idle_rounds=$((idle_rounds + 1))
      # Queue fully claimed (or empty). Exit after a short settle so late writers can append.
      [[ "$idle_rounds" -ge 3 ]] && break
      sleep 5
    fi
  done
}

{
  echo "===== FULL HYBRID GRID ${GRID_DEVICE} $(date -Iseconds) ====="
  echo "GPU_IDS=$GPU_IDS methods=${METHODS[*]} seeds=${SEEDS[*]}"
} | tee -a "$LOG"

# Only one process should build. Others wait for a non-empty queue.
# Set FORCE_BUILD_QUEUE=1 to rebuild; SKIP_BUILD_QUEUE=1 to never rebuild.
if [[ "${FORCE_BUILD_QUEUE:-0}" == "1" ]]; then
  build_queue
elif [[ "${SKIP_BUILD_QUEUE:-0}" == "1" ]]; then
  echo "skip build_queue (SKIP_BUILD_QUEUE=1); queue_lines=$(wc -l < "$QUEUE" 2>/dev/null || echo 0)" | tee -a "$LOG"
elif [[ ! -s "$QUEUE" ]]; then
  {
    flock 8
    if [[ ! -s "$QUEUE" ]]; then
      build_queue
    fi
  } 8>>"$LOGDIR/full_hybrid_grid.lock"
else
  echo "reuse existing queue_lines=$(wc -l < "$QUEUE") (set FORCE_BUILD_QUEUE=1 to rebuild)" | tee -a "$LOG"
fi

# Wait until queue exists (peer may still be building)
for _ in $(seq 1 60); do
  [[ -s "$QUEUE" ]] && break
  sleep 1
done
[[ -s "$QUEUE" ]] || { echo "ERROR: empty queue" | tee -a "$LOG"; exit 1; }

claim_and_run

echo "===== FULL HYBRID GRID ${GRID_DEVICE} DONE $(date -Iseconds) =====" | tee -a "$LOG"
echo "done=$(date -Iseconds) device=$GRID_DEVICE" > "$STATUS"

# Only one designated worker refreshes analysis (avoid duplicate analyze races)
if [[ "${ANALYZE_ON_DONE:-0}" == "1" ]]; then
  docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu \
    artifacts/full_study/misspec_experiment/analyze_hybrid_by_cell.py 2>&1 | tee -a "$LOG" || true
fi
