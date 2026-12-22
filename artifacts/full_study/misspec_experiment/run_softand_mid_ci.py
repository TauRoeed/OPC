#!/usr/bin/env python3
"""SoftAND* / SoftThresh / R* H−NLL across γ (whatever tags exist)."""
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


def pick_tag(cands: list[str]) -> tuple[str, pd.DataFrame]:
    best_tag, best, best_n = "", pd.DataFrame(), -1
    for t in cands:
        d = load(t)
        if d.empty:
            continue
        n = d["seed"].nunique()
        if n > best_n:
            best_tag, best, best_n = t, d, n
    return best_tag, best


def table(name: str, g0_cands: list[str], pairs: list[tuple[float, list[str]]]):
    t0, d0 = pick_tag(g0_cands)
    print(f"\n=== {name} (γ0 tag={t0 or 'MISSING'}) ===")
    if d0.empty:
        print("no γ=0")
        return
    piv0 = d0.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
    print(f"{'g':>6} {'tag':<28} {'n':>3} {'H-NLL':>8} {'CI':>20} {'sgn':>6}")
    for g, cands in pairs:
        tag, d = pick_tag(cands)
        if d.empty:
            print(f"{g:6g} {'MISSING':<28}")
            continue
        piv = d.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
        if "hybrid_seq_f0.5" not in piv.columns or "nll" not in piv.columns:
            print(f"{g:6g} {tag:<28} incomplete")
            continue
        hn = 100 * (piv["hybrid_seq_f0.5"] - piv["nll"]).to_numpy()
        m, lo, hi, n = ci(hn)
        print(f"{g:6g} {tag:<28} {n:3d} {m:+8.2f} [{lo:+7.2f},{hi:+7.2f}] {int((hn>0).sum()):2d}/{n}")
        seeds = sorted(set(piv0.index) & set(piv.index))
        if g != 0 and seeds and "hybrid_seq_f0.5" in piv0.columns:
            d0v = 100 * (piv0.loc[seeds, "hybrid_seq_f0.5"] - piv0.loc[seeds, "nll"]).to_numpy()
            d1v = 100 * (piv.loc[seeds, "hybrid_seq_f0.5"] - piv.loc[seeds, "nll"]).to_numpy()
            did = d1v - d0v
            dm, dlo, dhi, dn = ci(did)
            print(f"       DiD0→g: {dm:+.2f} [{dlo:+.2f},{dhi:+.2f}] n={dn} signs={int((did>0).sum())}/{dn}")


def main():
    gammas = [0, 0.25, 0.5, 0.75, 1, 2, 4, 10, 100]
    table(
        "SoftThreshτ1.5",
        ["nlres_h1_st15_g0"],
        [(g, [f"nlres_h1_st15_g{g:g}"]) for g in gammas],
    )
    table(
        "SoftAND*",
        ["nlres_h1b_softand_g0", "nlres_h1_softand_g0", "nlres_h1_adapt_softand_g0"],
        [
            (0, ["nlres_h1b_softand_g0", "nlres_h1_softand_g0"]),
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
    table(
        "R*",
        ["nlres_h1_rstar_f05_g0"],
        [
            (0, ["nlres_h1_rstar_f05_g0"]),
            (0.25, ["nlres_h1_rstar_f05_g0.25"]),
            (0.5, ["nlres_h1_rstar_f05_g0.5"]),
            (0.75, ["nlres_h1_rstar_f05_g0.75"]),
            (1, ["nlres_h1_rstar_f05_g1"]),
            (2, ["nlres_h1_rstar_f05_g2"]),
            (4, ["nlres_h1_rstar_f05_g4"]),
        ],
    )


if __name__ == "__main__":
    main()
