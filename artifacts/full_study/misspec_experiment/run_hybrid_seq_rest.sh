#!/bin/bash
# Backfill confirmatory hybrid_seq f=0.25 and f=0.75 into existing H1 run tags.
set -euo pipefail
cd /home/roee/git-repos/OPC
LOG=artifacts/full_study/misspec_experiment/logs/hybrid_seq_rest.log
mkdir -p artifacts/full_study/misspec_experiment/logs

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
  --bias-configs high
  --policy-transform linear
  --num-gpus 4
  --max-workers 2
  --min-workers 1
  --skip-completed
  --slim
  --require-cuda
  --emb-dir BPR/embeddings
  --out-dir artifacts/full_study
  --stage confirmatory
  --methods hybrid_seq_f0.25 hybrid_seq_f0.75
)

SOFTAND_SPEC='m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2'
RSTAR_SPEC='s=1,m=4,psi=tanh'

run_arm() {
  local tag="$1"; shift
  echo "===== START $tag $(date -Iseconds) =====" | tee -a "$LOG"
  docker run --rm --gpus all --shm-size=128g \
    -v /home/roee/git-repos/OPC:/app -w /app \
    opc:gpu -m training.run_full_study_parallel \
    "${COMMON[@]}" "$@" --run-tag "$tag" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  echo "===== END $tag rc=$rc $(date -Iseconds) =====" | tee -a "$LOG"
  return $rc
}

{
  echo "===== HYBRID SEQ REST (f=0.25,0.75) QUEUE $(date -Iseconds) ====="
} | tee -a "$LOG"

for g in 0 0.5 100; do
  kind=softand
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1_softand_g${g}" \
    --seeds 310 311 312 313 314 315 316 317 318 319 \
    --residual-kind "$kind" \
    --residual-spec "$SOFTAND_SPEC" \
    --residual-gamma "$g"
done

for g in 0 0.5; do
  kind=rstar
  if [[ "$g" == "0" ]]; then kind=none; fi
  run_arm "nlres_h1_rstar_g${g}" \
    --seeds 300 301 302 303 304 305 306 307 308 309 \
    --residual-kind "$kind" \
    --residual-spec "$RSTAR_SPEC" \
    --residual-gamma "$g"
done

echo "===== ANALYZE ALL f $(date -Iseconds) =====" | tee -a "$LOG"
docker run --rm -v /home/roee/git-repos/OPC:/app -w /app --entrypoint python opc:gpu - <<'PY' 2>&1 | tee -a "$LOG"
from pathlib import Path
import pandas as pd, json, numpy as np
from scipy import stats

def load(tag):
    run = Path("artifacts/full_study")/f"run_{tag}"
    gamma = float(tag.rsplit("_g", 1)[-1])
    rows = []
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        df = pd.read_csv(sm)
        seed = int(str(sm.parent.name).split("seed=")[1].split("__")[0])
        for method, g in df.groupby("method", sort=False):
            r = g.iloc[-1]
            if int(r.get("train_size", 0) or 0) <= 0:
                continue
            rows.append(dict(tag=tag, gamma=gamma, seed=seed, method=str(method),
                             greedy=float(r.policy_rewards_greedy)))
    return pd.DataFrame(rows)

def report(tags, label, out_prefix):
    df = pd.concat([load(t) for t in tags], ignore_index=True)
    df.to_csv(f"artifacts/full_study/misspec_experiment/hybrid_seq_h1/{out_prefix}_arm_values_allf.csv", index=False)
    lines = [f"### {label} all f ###"]
    summary = {}
    hybrids = ["hybrid_seq_f0.25", "hybrid_seq_f0.5", "hybrid_seq_f0.75"]
    for gamma in sorted(df.gamma.unique()):
        piv = df[df.gamma == gamma].pivot_table(index="seed", columns="method", values="greedy")
        means = {m: float(100 * piv[m].mean()) for m in piv.columns}
        lines.append(f"gamma={gamma:g} mean CTR pt: " + ", ".join(f"{m}={means[m]:.2f}" for m in sorted(means)))
        gsum = {"means_pt": means, "hybrids": {}}
        for h in hybrids:
            if h not in piv.columns:
                continue
            hs = {}
            for base in ("nll", "opc", "nll_dr"):
                if base not in piv.columns:
                    continue
                d = 100 * (piv[h] - piv[base])
                n = int(d.notna().sum())
                mean = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
                t = float(stats.t.ppf(0.975, n - 1)) if n >= 2 else float("nan")
                lo, hi = (mean - t * se, mean + t * se) if n >= 2 else (float("nan"), float("nan"))
                hs[f"vs_{base}"] = dict(mean=mean, ci95=[lo, hi], signs=int((d > 0).sum()), n=n)
                lines.append(f"  {h} vs {base}: {mean:+.2f} CI[{lo:+.2f},{hi:+.2f}] signs {int((d>0).sum())}/{n}")
            gsum["hybrids"][h] = hs
        summary[str(gamma)] = gsum
        lines.append("")
    text = "\n".join(lines) + "\n"
    Path(f"artifacts/full_study/misspec_experiment/hybrid_seq_h1/{out_prefix}_allf_report.txt").write_text(text)
    Path(f"artifacts/full_study/misspec_experiment/hybrid_seq_h1/{out_prefix}_allf_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(text)

report(["nlres_h1_softand_g0", "nlres_h1_softand_g0.5", "nlres_h1_softand_g100"], "SoftAND*", "softand")
report(["nlres_h1_rstar_g0", "nlres_h1_rstar_g0.5"], "R*", "rstar")
PY

echo "===== HYBRID SEQ REST ALL DONE $(date -Iseconds) =====" | tee -a "$LOG"
