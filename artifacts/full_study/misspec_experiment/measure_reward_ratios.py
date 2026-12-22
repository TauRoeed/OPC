#!/usr/bin/env python3
"""Measure realized GT vs misspec reward/logit ratios as a function of γ.

γ is *designed* as residual-to-linear SD ratio (φ unit-SD, scaled by α).
This script reports the *realized* quantities after world build + offset' recalib:

  sd_ratio      = sd(γ·α·φ) / sd(linear)          ≈ γ by construction
  var_share_φ   = sd(res)^2 / (sd(lin)^2 + sd(res)^2)
  mean_q_full   = E[σ(lin + b' + res)]             (true CTR under uniform pairs)
  mean_q_gt     = E[σ(lin + b')]                   (GT bilinear only, same b')
  mean_q_φ      = E[σ(b' + res)]                   (misspec channel alone)
  reward_ratio  = mean_q_full / mean_q_gt          (true reward inflation vs GT)
  ctr_lift_φ    = mean_q_full - mean_q_gt          (absolute CTR points from φ)
  share_lift    = ctr_lift_φ / mean_q_full         (fraction of mean reward due to φ)

Writes:
  hybrid_by_cell/reward_ratios.csv
  hybrid_by_cell/reward_ratios_summary.csv
  hybrid_by_cell/REWARD_RATIOS.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from utils.representation_bias import WorldConfig, build_world

OUT = Path("artifacts/full_study/misspec_experiment/hybrid_by_cell")
EMB_DIR = Path("BPR/embeddings")

FAMILIES = [
    ("rstar", "R*", "s=1,m=4,psi=tanh"),
    ("softand", "SoftAND*", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2"),
    ("softthresh", "SoftThreshτ1.5", "m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2"),
]

# Dense dial covering mid → φ-dominated; include SoftThresh@0.5 explicitly.
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 10.0, 100.0]
SEEDS = list(range(300, 340))  # n=40, aligned with confirmatory hybrid seeds
N_PAIRS = 50_000
BIAS = "high"


def load_ml_emb():
    return (
        np.load(EMB_DIR / "ml_user_factors.npy"),
        np.load(EMB_DIR / "ml_item_factors.npy"),
        np.load(EMB_DIR / "ml_item_bias.npy"),
    )


def measure_one(X, A, item_bias, kind: str, spec: str, gamma: float, seed: int) -> dict:
    cfg = WorldConfig()
    rk = "none" if gamma <= 0 else kind
    w = build_world(
        X, A, BIAS, seed=seed, config=cfg, item_bias=item_bias,
        residual_gamma=float(gamma), residual_kind=rk, residual_spec=spec,
    )
    env = w["env"]
    ww = w.get("world", {}) if isinstance(w.get("world"), dict) else {}
    rng = np.random.default_rng(derive := (seed * 1_000_003 + 17))
    del derive
    n_u, n_a = int(env.emb_x.shape[0]), int(env.emb_a.shape[0])
    u = rng.integers(0, n_u, size=N_PAIRS)
    a = rng.integers(0, n_a, size=N_PAIRS)
    dots = np.einsum("ij,ij->i", env.emb_x[u], env.emb_a[a], dtype=np.float64)
    lin = float(env.scale) * dots
    off = float(getattr(env, "offset_prime", env.offset))
    if getattr(env, "residual_active", False) and gamma > 0:
        phi = env._phi_pairs(u, a)
        res = float(env.gamma) * float(env.alpha) * np.asarray(phi, dtype=np.float64)
    else:
        res = np.zeros_like(lin)
    q_full = expit(lin + off + res)
    q_gt = expit(lin + off)
    q_phi = expit(off + res)
    sd_lin = float(np.std(lin))
    sd_res = float(np.std(res))
    sd_ratio = sd_res / max(sd_lin, 1e-12)
    var_share = (sd_res ** 2) / max(sd_lin ** 2 + sd_res ** 2, 1e-12)
    mean_full = float(q_full.mean())
    mean_gt = float(q_gt.mean())
    mean_phi = float(q_phi.mean())
    lift = mean_full - mean_gt
    return dict(
        family=kind,
        gamma=float(gamma),
        seed=int(seed),
        alpha=float(getattr(env, "alpha", float("nan"))),
        scale=float(env.scale),
        offset_prime=off,
        sd_lin=sd_lin,
        sd_res=sd_res,
        sd_ratio=sd_ratio,
        var_share_phi=var_share,
        mean_q_full=mean_full,
        mean_q_gt=mean_gt,
        mean_q_phi=mean_phi,
        reward_ratio_full_over_gt=mean_full / max(mean_gt, 1e-12),
        ctr_lift_phi=lift,
        share_lift_phi=lift / max(mean_full, 1e-12),
        reference_ctr=ww.get("reference_ctr"),
        best_item_ctr=ww.get("best_item_ctr"),
        logging_ctr=ww.get("logging_ctr_softmax"),
    )


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fam, g), sub in df.groupby(["family", "gamma"], sort=True):
        row = {"family": fam, "gamma": g, "n": len(sub)}
        for col in (
            "sd_ratio", "var_share_phi", "mean_q_full", "mean_q_gt", "mean_q_phi",
            "reward_ratio_full_over_gt", "ctr_lift_phi", "share_lift_phi",
            "best_item_ctr", "logging_ctr",
        ):
            x = sub[col].astype(float).to_numpy()
            x = x[np.isfinite(x)]
            if x.size == 0:
                row[f"{col}_mean"] = float("nan")
                row[f"{col}_lo"] = float("nan")
                row[f"{col}_hi"] = float("nan")
                continue
            m = float(x.mean())
            if x.size == 1:
                lo = hi = m
            else:
                se = float(x.std(ddof=1) / np.sqrt(x.size))
                # normal approx; n=20
                lo, hi = m - 1.96 * se, m + 1.96 * se
            row[f"{col}_mean"] = m
            row[f"{col}_lo"] = lo
            row[f"{col}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def write_md(summary: pd.DataFrame, label_map: dict[str, str]) -> str:
    lines = [
        "# Realized GT vs misspec reward ratios vs γ",
        "",
        "Uniform (user, item) pairs on MovieLens BPR factors; bias=`high`; seeds 300–319.",
        "Designed: residual = γ·α·φ with unit-SD φ, so **sd_ratio ≈ γ**. "
        "Reward ratios use the same recalibrated offset b'(γ).",
        "",
        "| family | γ | sd_ratio | var_share_φ | E[q_full] | E[q_GT] | reward_ratio | CTR lift φ | share of E[q] from φ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.sort_values(["family", "gamma"]).iterrows():
        lab = label_map.get(r.family, r.family)
        lines.append(
            f"| {lab} | {r.gamma:g} | "
            f"{r.sd_ratio_mean:.3f} [{r.sd_ratio_lo:.3f},{r.sd_ratio_hi:.3f}] | "
            f"{100*r.var_share_phi_mean:.1f}% | "
            f"{100*r.mean_q_full_mean:.2f}% | {100*r.mean_q_gt_mean:.2f}% | "
            f"{r.reward_ratio_full_over_gt_mean:.3f} | "
            f"{100*r.ctr_lift_phi_mean:+.2f}pt | "
            f"{100*r.share_lift_phi_mean:.1f}% |"
        )
    lines += [
        "",
        "**Reading.** `sd_ratio≈γ` confirms the dial. SoftAND/SoftThresh at γ=0.5 keep "
        "`var_share_φ≈20%` so the linear GT channel still dominates ranking — consistent with "
        "null mid-γ DiD. At γ=100, φ owns nearly all logit variance.",
        "",
    ]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, A, item_bias = load_ml_emb()
    rows = []
    label_map = {k: lab for k, lab, _ in FAMILIES}
    for kind, _lab, spec in FAMILIES:
        for g in GAMMAS:
            for seed in SEEDS:
                rows.append(measure_one(X, A, item_bias, kind, spec, g, seed))
            print(f"done {kind} γ={g}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reward_ratios.csv", index=False)
    summary = summarize(df)
    # attach pretty labels
    summary.insert(1, "label", summary["family"].map(label_map))
    summary.to_csv(OUT / "reward_ratios_summary.csv", index=False)
    md = write_md(summary, label_map)
    (OUT / "REWARD_RATIOS.md").write_text(md)
    (OUT / "reward_ratios_meta.json").write_text(
        json.dumps(
            {
                "gammas": GAMMAS,
                "seeds": SEEDS,
                "n_pairs": N_PAIRS,
                "bias": BIAS,
                "families": [{"kind": k, "label": lab, "spec": sp} for k, lab, sp in FAMILIES],
            },
            indent=2,
        )
    )
    print(md)
    print(f"\nWrote {OUT / 'reward_ratios.csv'} and REWARD_RATIOS.md")


if __name__ == "__main__":
    main()
