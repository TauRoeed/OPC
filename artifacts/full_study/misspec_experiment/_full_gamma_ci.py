#!/usr/bin/env python3
"""Full SoftThresh / SoftAND / R* hybrid γ-grid CIs (whatever seeds exist)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("artifacts/full_study")
METHODS = ("opc", "nll", "hybrid_seq_f0.5")


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (float("nan"),) * 4
    m = float(x.mean())
    if n == 1:
        return m, m, m, 1
    se = float(x.std(ddof=1) / np.sqrt(n))
    t = float(stats.t.ppf(0.975, n - 1))
    return m, m - t * se, m + t * se, n


def load(tag: str) -> pd.DataFrame:
    rows = []
    run = ROOT / f"run_{tag}"
    if not run.is_dir():
        return pd.DataFrame()
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        seed = int(re.search(r"seed=(\d+)", sm.parent.name).group(1))
        df = pd.read_csv(sm)
        for _, r in df.iterrows():
            m = str(r.get("method", ""))
            if m not in METHODS:
                continue
            g = r.get("policy_rewards_greedy")
            if g is None or not np.isfinite(g):
                continue
            rows.append(dict(seed=seed, method=m, greedy=float(g)))
    return pd.DataFrame(rows)


def pick(cands):
    best, bt, bn = pd.DataFrame(), "", -1
    for t in cands:
        d = load(t)
        if d.empty:
            continue
        n = d.seed.nunique()
        if n > bn:
            best, bt, bn = d, t, n
    return bt, best


def dump(name, g0_cands, pairs):
    t0, d0 = pick(g0_cands)
    print(f"\n### {name}  (γ0={t0 or 'MISSING'})")
    if d0.empty:
        print("no data")
        return
    piv0 = d0.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
    print(f"{'g':>6} {'n':>3} {'H-NLL':>8} {'95% CI':>22} {'sgn':>7} {'OPC-NLL':>8} {'DiD vs 0':>24}")
    for g, cands in pairs:
        tag, d = pick(cands)
        if d.empty:
            print(f"{g:6g} MISSING")
            continue
        piv = d.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
        if "hybrid_seq_f0.5" not in piv.columns or "nll" not in piv.columns:
            print(f"{g:6g} incomplete")
            continue
        hn = 100 * (piv["hybrid_seq_f0.5"] - piv["nll"]).to_numpy()
        on = 100 * (piv["opc"] - piv["nll"]).to_numpy() if "opc" in piv.columns else np.full_like(hn, np.nan)
        m, lo, hi, n = ci(hn)
        mo, _, _, _ = ci(on)
        did_s = ""
        if g != 0 and "hybrid_seq_f0.5" in piv0.columns:
            seeds = sorted(set(piv0.index) & set(piv.index))
            if seeds:
                d0v = 100 * (piv0.loc[seeds, "hybrid_seq_f0.5"] - piv0.loc[seeds, "nll"]).to_numpy()
                d1v = 100 * (piv.loc[seeds, "hybrid_seq_f0.5"] - piv.loc[seeds, "nll"]).to_numpy()
                did = d1v - d0v
                dm, dlo, dhi, _ = ci(did)
                did_s = f"{dm:+.2f} [{dlo:+.2f},{dhi:+.2f}]"
        print(
            f"{g:6g} {n:3d} {m:+8.2f} [{lo:+7.2f},{hi:+7.2f}] "
            f"{int((hn > 0).sum()):2d}/{n} {mo:+8.2f} {did_s:>24}"
        )


def main():
    print("# Full hybrid results (greedy CTR points)")
    dump(
        "SoftThresh τ1.5",
        ["nlres_h1_st15_g0"],
        [(g, [f"nlres_h1_st15_g{g:g}"]) for g in [0, 0.25, 0.5, 0.75, 1, 2, 4, 10, 100]],
    )
    dump(
        "SoftAND*",
        ["nlres_h1b_softand_g0", "nlres_h1_softand_g0"],
        [
            (0, ["nlres_h1b_softand_g0"]),
            (0.25, ["nlres_h1_softand_g0.25"]),
            (0.5, ["nlres_h1b_softand_g0.5", "nlres_h1_softand_g0.5"]),
            (0.75, ["nlres_h1_softand_g0.75"]),
            (1, ["nlres_h1_softand_g1"]),
            (2, ["nlres_h1_softand_g2"]),
            (4, ["nlres_h1_softand_g4"]),
            (10, ["nlres_h1_softand_g10"]),
            (100, ["nlres_h1b_softand_g100", "nlres_h1_softand_g100", "nlres_h1_adapt_softand_g100"]),
        ],
    )
    dump(
        "R*",
        ["nlres_h1_rstar_f05_g0"],
        [(g, [f"nlres_h1_rstar_f05_g{g:g}"]) for g in [0, 0.25, 0.5, 0.75, 1, 2, 4]],
    )

    print("\n### Absolute CTR% at key cells")
    print(f"{'cell':<12} {'n':>3}  hybrid                 NLL                   OPC")
    for label, tag in [
        ("ST g0", "nlres_h1_st15_g0"),
        ("ST g0.5", "nlres_h1_st15_g0.5"),
        ("ST g2", "nlres_h1_st15_g2"),
        ("ST g100", "nlres_h1_st15_g100"),
        ("SA g0", "nlres_h1b_softand_g0"),
        ("SA g0.5", "nlres_h1b_softand_g0.5"),
        ("SA g1", "nlres_h1_softand_g1"),
        ("R* g0", "nlres_h1_rstar_f05_g0"),
        ("R* g0.25", "nlres_h1_rstar_f05_g0.25"),
        ("R* g0.5", "nlres_h1_rstar_f05_g0.5"),
        ("R* g1", "nlres_h1_rstar_f05_g1"),
        ("R* g2", "nlres_h1_rstar_f05_g2"),
        ("R* g4", "nlres_h1_rstar_f05_g4"),
    ]:
        d = load(tag)
        if d.empty:
            continue
        piv = d.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
        parts = []
        for m in METHODS:
            if m not in piv.columns:
                parts.append(f"{'—':>21}")
                continue
            mean, lo, hi, n = ci(100 * piv[m].to_numpy())
            parts.append(f"{mean:5.2f} [{lo:5.2f},{hi:5.2f}]")
        print(f"{label:<12} {piv.shape[0]:3d}  " + "  ".join(parts))


if __name__ == "__main__":
    main()
