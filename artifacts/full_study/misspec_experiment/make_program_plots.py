#!/usr/bin/env python3
"""Plots for SoftAND / ST / bias / infinity / MLP report (reviewer-aligned)."""
from __future__ import annotations
import math, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY = Path("artifacts/full_study")
FIG = Path("artifacts/full_study/misspec_experiment/paper/figs")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def tcrit(n):
    return {5: 2.776, 10: 2.262, 20: 2.093}.get(n, 1.96 + 2.4 / max(n - 1, 1))


def mean_ci(xs):
    xs = [x for x in xs if x == x]
    n = len(xs)
    if not n:
        return float("nan"), float("nan"), float("nan")
    m = statistics.fmean(xs)
    if n == 1:
        return m, float("nan"), float("nan")
    h = tcrit(n) * statistics.stdev(xs) / math.sqrt(n)
    return m, m - h, m + h


def pct(v):
    return v * 100 if abs(v) <= 1.5 else v


def load(tag):
    root = STUDY / f"run_{tag}"
    if not root.exists():
        return pd.DataFrame()
    rows = []
    for f in root.rglob("runs_long.csv"):
        seed = None
        for part in f.parts:
            for tok in part.split("__"):
                if tok.startswith("seed="):
                    try:
                        seed = int(tok.split("=", 1)[1])
                    except Exception:
                        pass
        df = pd.read_csv(f)
        if "is_winning_run" in df.columns:
            w = df[df.is_winning_run.astype(str).str.lower().isin(["1", "true"])]
            if len(w):
                df = w
        df = df.copy()
        df["seed"] = seed
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_summary(tag):
    root = STUDY / f"run_{tag}"
    if not root.exists():
        return pd.DataFrame()
    rows = []
    for f in root.rglob("summary_metrics.csv"):
        seed = None
        for tok in f.parts[-2].split("__"):
            if tok.startswith("seed="):
                try:
                    seed = int(tok.split("=", 1)[1])
                except Exception:
                    pass
        df = pd.read_csv(f)
        df = df.copy()
        df["seed"] = seed
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def ladder(tag, methods=("opc", "nll", "hybrid_seq_f0.5"), source="runs"):
    df = load(tag) if source == "runs" else load_summary(tag)
    if df.empty:
        return None
    out = []
    for n in sorted(df.train_size.unique()):
        sub = df[df.train_size == n]
        by = defaultdict(dict)
        for _, r in sub.iterrows():
            by[r.seed][r.method] = r
        row = {"N": int(n)}
        for m in methods:
            vs = []
            for md in by.values():
                if m in md:
                    vs.append(pct(float(md[m].policy_rewards_greedy)))
            mm, lo, hi = mean_ci(vs)
            row[m] = mm
            row[f"{m}_lo"] = lo
            row[f"{m}_hi"] = hi
        Ds = []
        for md in by.values():
            if "opc" in md and "nll" in md:
                Ds.append(
                    pct(float(md["opc"].policy_rewards_greedy))
                    - pct(float(md["nll"].policy_rewards_greedy))
                )
        mD, lo, hi = mean_ci(Ds)
        row["D"] = mD
        row["D_lo"] = lo
        row["D_hi"] = hi
        out.append(row)
    return pd.DataFrame(out)


def errbar(ax, Ns, m, lo, hi, **kw):
    yerr = np.vstack([np.array(m) - np.array(lo), np.array(hi) - np.array(m)])
    ax.errorbar(Ns, m, yerr=yerr, capsize=2.5, marker="o", lw=1.4, ms=4, **kw)


# ---- Fig1 left: raw D overlay γ∈{0,0.5,2} ----
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=False)
ax = axes[0]
curves = {}
for g, color in [("0", "#444444"), ("0.5", "#2a6fbb"), ("2", "#c0392b")]:
    L = ladder(f"scale_sm_softand_g{g}")
    if L is None:
        continue
    curves[g] = L
    errbar(ax, L.N, L.D, L.D_lo, L.D_hi, color=color, label=fr"$\gamma={g}$")
# free mega-N as disconnected markers
for g, color in [("0.5", "#2a6fbb"), ("2", "#c0392b")]:
    Lf = ladder(f"scale_inf_free_softand_g{g}")
    if Lf is None or Lf.empty:
        continue
    Lf = Lf[Lf.N >= 1_600_000]
    if Lf.empty:
        continue
    ax.errorbar(
        Lf.N, Lf.D,
        yerr=np.vstack([Lf.D - Lf.D_lo, Lf.D_hi - Lf.D]),
        fmt="s", color=color, capsize=2.5, ms=5, linestyle="none",
        label=fr"$\gamma={g}$ free mega-$N$",
    )
ax.axhline(0, color="black", lw=0.8, alpha=0.5)
ax.set_xscale("log")
ax.set_xlabel(r"$N_{\mathrm{train}}$")
ax.set_ylabel(r"$D=V_{\mathrm{OPC}}-V_{\mathrm{NLL}}$ (pp)")
ax.set_title(r"SoftAND raw $D$ (bias=high)")
ax.legend(frameon=False, fontsize=6.5)

# ---- Fig1 right: DiD vs γ=0 ----
ax = axes[1]
if "0" in curves:
    base = curves["0"].set_index("N")
    for g, color in [("0.5", "#2a6fbb"), ("2", "#c0392b")]:
        if g not in curves:
            continue
        L = curves[g].set_index("N")
        Ns = sorted(set(base.index) & set(L.index))
        # per-seed DiD needs seed join; approximate mean DiD = meanD(g)-meanD(0)
        # Prefer seed-level from paired loads:
        df0 = load(f"scale_sm_softand_g0")
        dfg = load(f"scale_sm_softand_g{g}")
        rows = []
        for n in Ns:
            by0 = defaultdict(dict)
            byg = defaultdict(dict)
            for _, r in df0[df0.train_size == n].iterrows():
                by0[r.seed][r.method] = r
            for _, r in dfg[dfg.train_size == n].iterrows():
                byg[r.seed][r.method] = r
            dids = []
            for s in set(by0) & set(byg):
                if all(m in by0[s] and m in byg[s] for m in ("opc", "nll")):
                    D0 = pct(float(by0[s]["opc"].policy_rewards_greedy)) - pct(float(by0[s]["nll"].policy_rewards_greedy))
                    Dg = pct(float(byg[s]["opc"].policy_rewards_greedy)) - pct(float(byg[s]["nll"].policy_rewards_greedy))
                    dids.append(Dg - D0)
            m, lo, hi = mean_ci(dids)
            rows.append({"N": n, "DiD": m, "lo": lo, "hi": hi})
        R = pd.DataFrame(rows)
        errbar(ax, R.N, R.DiD, R.lo, R.hi, color=color, label=fr"DiD $\gamma={g}$ vs $0$")
ax.axhline(0, color="black", lw=0.8, alpha=0.5)
ax.set_xscale("log")
ax.set_xlabel(r"$N_{\mathrm{train}}$")
ax.set_ylabel(r"$\mathrm{DiD}=D(\gamma)-D(0)$ (pp)")
ax.set_title(r"SoftAND DiD nets out $\gamma=0$")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig_softand_D_vs_N.pdf")
fig.savefig(FIG / "fig_softand_D_vs_N.png")
fig.savefig(FIG / "fig_softand_did.pdf")
fig.savefig(FIG / "fig_softand_did.png")
plt.close()

# ---- Absolute CTR SoftAND γ=2 ----
fig, ax = plt.subplots(figsize=(4.2, 3.0))
L = ladder("scale_sm_softand_g2")
for m, c, lab in [
    ("opc", "#c0392b", "OPC"),
    ("nll", "#2a6fbb", "NLL"),
    ("hybrid_seq_f0.5", "#27ae60", "Hybrid $f{=}0.5$"),
]:
    errbar(ax, L.N, L[m], L[f"{m}_lo"], L[f"{m}_hi"], color=c, label=lab)
ax.set_xscale("log")
ax.set_xlabel(r"$N$")
ax.set_ylabel("Greedy CTR %")
ax.set_title(r"SoftAND $\gamma=2$ linear schedule (bias=high)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_softand_g2_abs.pdf")
fig.savefig(FIG / "fig_softand_g2_abs.png")
plt.close()

# ---- Capacity panel: SoftAND MLP + R* mlp256 ----
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for tag, lab, c in [
    ("scale_sm_softand_g2", "SoftAND linear", "#444"),
    ("scale_sm_softand_g2_mlp64", "SoftAND mlp64", "#e67e22"),
    ("scale_sm_softand_g2_mlp256", "SoftAND mlp256", "#8e44ad"),
]:
    L = ladder(tag)
    if L is None:
        continue
    errbar(ax, L.N, L.D, L.D_lo, L.D_hi, color=c, label=lab)
Lr = ladder("scale_cap_rstar_g2_mlp256", source="summary")
if Lr is not None and not Lr.empty:
    errbar(ax, Lr.N, Lr.D, Lr.D_lo, Lr.D_hi, color="#16a085", label=r"$R^\star$ mlp256")
# shade SoftAND MLP beyond last measured if still only ≤100k
ax.axvspan(100000, 400000, color="#e67e22", alpha=0.08, label="SoftAND MLP $>100$k (extend in flight)")
ax.axhline(0, color="black", lw=0.8, alpha=0.5)
ax.set_xscale("log")
ax.set_xlabel(r"$N$")
ax.set_ylabel(r"$D$ (pp)")
ax.set_title(r"Capacity @ $\gamma=2$ (incomplete SoftAND MLP)")
ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig(FIG / "fig_mlp_vs_linear_g2.pdf")
fig.savefig(FIG / "fig_mlp_vs_linear_g2.png")
fig.savefig(FIG / "fig_capacity_panel.pdf")
fig.savefig(FIG / "fig_capacity_panel.png")
plt.close()

# ---- Bias axes ----
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=True)
labels = ["warp85", "group85", "vector85", "all50"]
tags = [
    "scale_bias_st15_g0.5_warp85",
    "scale_bias_st15_g0.5_group85",
    "scale_bias_st15_g0.5_vector85",
    "scale_bias_st15_g0.5_all50",
]
for ax, Ntarget, title in zip(axes, [12500, 100000], [r"$N=12.5$k", r"$N=100$k"]):
    Ds, los, his = [], [], []
    for tag in tags:
        L = ladder(tag)
        r = L[L.N == Ntarget].iloc[0]
        Ds.append(r.D)
        los.append(r.D_lo)
        his.append(r.D_hi)
    x = np.arange(len(labels))
    yerr = np.vstack([np.array(Ds) - np.array(los), np.array(his) - np.array(Ds)])
    colors = ["#3498db", "#e74c3c", "#9b59b6", "#2c3e50"]
    ax.bar(x, Ds, yerr=yerr, color=colors, capsize=3, width=0.7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title(title)
axes[0].set_ylabel(r"$D$ (pp)")
fig.suptitle(r"Embedding noise (kept labeled; all50@0.50 vs solos@0.85)", y=1.02, fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig_bias_axes_D.pdf")
fig.savefig(FIG / "fig_bias_axes_D.png")
plt.close()

# ---- Mega-N: do NOT visually join locked vs free as one continuous protocol ----
fig, ax = plt.subplots(figsize=(4.2, 3.0))
for g, c in [("0.5", "#2a6fbb"), ("2", "#c0392b")]:
    L = ladder(f"scale_sm_softand_g{g}")
    if L is not None:
        errbar(ax, L.N, L.D, L.D_lo, L.D_hi, color=c, label=fr"$\gamma={g}$ ladder (60-trial)")
    Lf = ladder(f"scale_inf_free_softand_g{g}")
    if Lf is not None and not Lf.empty:
        Lf = Lf[Lf.N >= 1_600_000]
        ax.errorbar(
            Lf.N, Lf.D,
            yerr=np.vstack([Lf.D - Lf.D_lo, Lf.D_hi - Lf.D]),
            fmt="s", color=c, capsize=2.5, ms=5, linestyle="none",
            label=fr"$\gamma={g}$ free mega-$N$",
        )
ax.axhline(0, color="black", lw=0.8, alpha=0.5)
ax.set_xscale("log")
ax.set_xlabel(r"$N$")
ax.set_ylabel(r"$D$ (pp)")
ax.set_title(r"SoftAND through $3.2$M (free HPO markers separate)")
ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig(FIG / "fig_infinity_softand.pdf")
fig.savefig(FIG / "fig_infinity_softand.png")
plt.close()

print("wrote figs to", FIG)
for p in sorted(FIG.glob("fig_*")):
    print(p.name)
