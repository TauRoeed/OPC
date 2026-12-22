#!/usr/bin/env python3
"""SoftAND DiD ladder + R* mlp256 D (bias=high identifying tags)."""
from __future__ import annotations
import math, statistics
from collections import defaultdict
from pathlib import Path
import pandas as pd

STUDY = Path("artifacts/full_study")


def tcrit(n):
    return {5: 2.776, 10: 2.262, 20: 2.093}.get(n, 1.96 + 2.4 / max(n - 1, 1))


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


def D_by_N(tag):
    df = load(tag)
    out = {}
    for n in sorted(df.train_size.unique()):
        sub = df[df.train_size == n]
        by = defaultdict(dict)
        for _, r in sub.iterrows():
            by[r.seed][r.method] = r
        Ds = []
        for md in by.values():
            if "opc" in md and "nll" in md:
                Ds.append(
                    pct(float(md["opc"].policy_rewards_greedy))
                    - pct(float(md["nll"].policy_rewards_greedy))
                )
        out[int(n)] = mean_ci(Ds)
    return out


def main():
    g0 = D_by_N("scale_sm_softand_g0")
    g05 = D_by_N("scale_sm_softand_g0.5")
    g2 = D_by_N("scale_sm_softand_g2")
    Ns = sorted(set(g0) | set(g05) | set(g2))
    print("N  D0  D0.5  D2  DiD0.5  DiD2")
    for n in Ns:
        d0, _, _, _ = g0.get(n, (float("nan"),) * 4)
        d05, _, _, _ = g05.get(n, (float("nan"),) * 4)
        d2, _, _, _ = g2.get(n, (float("nan"),) * 4)
        print(f"{n:7d}  {d0:+.2f}  {d05:+.2f}  {d2:+.2f}  {d05 - d0:+.2f}  {d2 - d0:+.2f}")

    rows = []
    for f in Path("artifacts/full_study/run_scale_cap_rstar_g2_mlp256").rglob("summary_metrics.csv"):
        df = pd.read_csv(f)
        seed = None
        for tok in f.parts[-2].split("__"):
            if tok.startswith("seed="):
                seed = int(tok.split("=")[1])
        df = df.copy()
        df["seed"] = seed
        rows.append(df)
    df = pd.concat(rows)
    print("\nR* g2 mlp256:")
    for n in sorted(df.train_size.unique()):
        sub = df[df.train_size == n]
        by = defaultdict(dict)
        for _, r in sub.iterrows():
            by[r.seed][r.method] = pct(float(r.policy_rewards_greedy))
        Ds = [by[s]["opc"] - by[s]["nll"] for s in by if "opc" in by[s] and "nll" in by[s]]
        m, lo, hi, nn = mean_ci(Ds)
        print(f"  N={n} D={m:+.2f} [{lo:+.2f},{hi:+.2f}] n={nn}")


if __name__ == "__main__":
    main()
