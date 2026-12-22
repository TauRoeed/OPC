#!/usr/bin/env python3
"""Quick SoftThresh τ1.5 γ-grid H−NLL / DiD table."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("artifacts/full_study")
METHODS = ("opc", "nll", "hybrid_seq_f0.5")
GAMMAS = [0, 0.25, 0.5, 0.75, 1, 2, 4, 10, 100]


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


def main():
    d0 = load("nlres_h1_st15_g0")
    print("SoftThresh τ1.5  H-NLL / OPC-NLL")
    print(f"{'g':>6} {'n':>3} {'H-NLL':>8} {'CI':>20} {'sgn':>6} {'OPC-NLL':>8}")
    for g in GAMMAS:
        d = load(f"nlres_h1_st15_g{g}")
        if d.empty:
            print(f"{g:6g} MISSING")
            continue
        piv = d.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
        hn = 100 * (piv["hybrid_seq_f0.5"] - piv["nll"]).to_numpy()
        on = 100 * (piv["opc"] - piv["nll"]).to_numpy()
        m, lo, hi, n = ci(hn)
        mo, _, _, _ = ci(on)
        print(f"{g:6g} {n:3d} {m:+8.2f} [{lo:+7.2f},{hi:+7.2f}] {int((hn > 0).sum()):2d}/{n} {mo:+8.2f}")

    print("\nDiD H-NLL vs g=0")
    piv0 = d0.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
    for g in GAMMAS:
        if g == 0:
            continue
        d = load(f"nlres_h1_st15_g{g}")
        if d.empty:
            continue
        piv = d.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
        seeds = sorted(set(piv0.index) & set(piv.index))
        d0v = 100 * (piv0.loc[seeds, "hybrid_seq_f0.5"] - piv0.loc[seeds, "nll"]).to_numpy()
        d1v = 100 * (piv.loc[seeds, "hybrid_seq_f0.5"] - piv.loc[seeds, "nll"]).to_numpy()
        did = d1v - d0v
        m, lo, hi, n = ci(did)
        print(f"0->{g:g}: {m:+.2f} [{lo:+.2f},{hi:+.2f}] n={n} signs={int((did > 0).sum())}/{n}")


if __name__ == "__main__":
    main()
