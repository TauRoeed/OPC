#!/usr/bin/env python3
"""Partial peek: SoftAND bias=none vs bias=high D(N), plus oracle ladder if present."""
from __future__ import annotations
import math, statistics
from collections import defaultdict
from pathlib import Path
import pandas as pd

STUDY = Path("artifacts/full_study")
ORACLE = Path("artifacts/full_study/misspec_experiment/novelty_oracle_ladder.csv")


def tcrit(n):
    return {5: 2.776, 8: 2.365, 10: 2.262}.get(n, 1.96 + 2.4 / max(n - 1, 1))


def mean_ci(xs):
    xs = [x for x in xs if x == x]
    n = len(xs)
    if not n:
        return float("nan"), float("nan"), float("nan"), 0
    m = statistics.fmean(xs)
    if n == 1:
        return m, float("nan"), float("nan"), 1
    h = tcrit(n) * statistics.stdev(xs) / math.sqrt(n)
    return m, m - h, m + h, n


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


def D_table(tag):
    df = load(tag)
    if df.empty:
        return []
    out = []
    for n in sorted(df.train_size.unique()):
        if int(n) <= 0:
            continue
        sub = df[df.train_size == n]
        by = defaultdict(dict)
        for _, r in sub.iterrows():
            by[r.seed][r.method] = r
        Ds, opc, nll = [], [], []
        for md in by.values():
            if "opc" in md and "nll" in md:
                o = pct(float(md["opc"].policy_rewards_greedy))
                nn = pct(float(md["nll"].policy_rewards_greedy))
                Ds.append(o - nn)
                opc.append(o)
                nll.append(nn)
        mD, lo, hi, nn = mean_ci(Ds)
        mo, _, _, _ = mean_ci(opc)
        mn, _, _, _ = mean_ci(nll)
        clear = "—" if nn < 3 else ("OPC" if lo > 0 else ("NLL" if hi < 0 else "unclear"))
        out.append((int(n), mo, mn, mD, lo, hi, nn, clear))
    return out


def main():
    print("=== SoftAND D = OPC−NLL (partial) ===")
    for label, tag in [
        ("bias=high γ=0", "scale_sm_softand_g0"),
        ("bias=none γ=0", "scale_sm_softand_g0_biasnone"),
        ("bias=high γ=0.5", "scale_sm_softand_g0.5"),
        ("bias=none γ=0.5", "scale_sm_softand_g0.5_biasnone"),
        ("bias=high γ=2", "scale_sm_softand_g2"),
        ("bias=none γ=2", "scale_sm_softand_g2_biasnone"),
        ("mlp64 γ=2 high", "scale_sm_softand_g2_mlp64"),
    ]:
        rows = D_table(tag)
        print(f"\n## {label}  ({tag})")
        if not rows:
            print("  (no data)")
            continue
        print("  N       CTR_opc  CTR_nll   D[CI]              n  clear")
        for n, o, nn, d, lo, hi, k, clear in rows:
            print(f"  {n:7d}  {o:6.2f}   {nn:6.2f}   {d:+.2f}[{lo:+.2f},{hi:+.2f}]  {k:2d}  {clear}")

    if ORACLE.exists():
        print("\n=== Oracle ladder B=V_val−V_lik (pt) ===")
        df = pd.read_csv(ORACLE)
        g = df.groupby(["kind", "gamma"], as_index=False).agg(B=("B", "mean"), n=("B", "count"))
        for _, r in g.sort_values(["kind", "gamma"]).iterrows():
            print(f"  {r['kind']:10s} γ={r['gamma']:<4}  B={100*r['B']:+.2f}pt  n={int(r['n'])}")
        # B(0) by bias is only none in this file
        b0 = df[(df.gamma <= 0) | (df.kind == "none")]
        if len(b0):
            print(f"\n  mean |B| at γ=0 cells: {100*b0['B'].abs().mean():.2f}pt")
    else:
        print("\n(oracle csv not ready)")


if __name__ == "__main__":
    main()
