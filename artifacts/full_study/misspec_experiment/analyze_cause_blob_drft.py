#!/usr/bin/env python3
"""Summarize CausE/BLOB DR fine-tune vs Phase-2 standalone."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("artifacts/full_study")
ME = ROOT / "misspec_experiment"


def _load_tag(tag: str) -> pd.DataFrame:
    rows = []
    base = ROOT / f"run_{tag}"
    if not base.exists():
        return pd.DataFrame()
    for summary in base.glob("dataset=*/summary_metrics.csv"):
        seed = int(str(summary.parent.name).split("seed=")[1].split("__")[0])
        df = pd.read_csv(summary)
        df["seed"] = seed
        df["tag"] = tag
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _greedy_by_method(df: pd.DataFrame, methods: list[str] | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    sub = df.copy()
    if "method" not in sub.columns:
        raise ValueError("summary_metrics missing method column")
    if methods:
        sub = sub[sub.method.isin(methods)].copy()
    # drop empty method rows if any
    sub = sub[sub.method.notna() & (sub.method.astype(str) != "")]
    return pd.DataFrame(dict(
        seed=sub["seed"].astype(int),
        method=sub["method"].astype(str),
        greedy=sub["policy_rewards_greedy"].astype(float) * 100.0,
        selection_metric=sub.get("selection_metric"),
    ))


def main() -> None:
    g0 = _load_tag("nlres_p2b_drft_rstar_g0")
    g5 = _load_tag("nlres_p2b_drft_rstar_g0.5")
    print(f"loaded g0 rows={len(g0)} g0.5 rows={len(g5)}")
    if g0.empty or g5.empty:
        print("incomplete; need both gammas")
        return

    a = _greedy_by_method(g0, [])
    b = _greedy_by_method(g5, [])
    a["gamma"] = 0.0
    b["gamma"] = 0.5
    long = pd.concat([a, b], ignore_index=True)
    print("\n=== DRFT levels (greedy CTR %) ===")
    piv = long.pivot_table(index="method", columns="gamma", values="greedy", aggfunc="mean")
    print(piv.to_string())
    print("\nn per cell:")
    print(long.groupby(["method", "gamma"]).size().to_string())

    # DiD within method
    print("\n=== Within-method DiD (γ0.5 − γ0) ===")
    for m, sub in long.groupby("method"):
        w = sub.pivot(index="seed", columns="gamma", values="greedy")
        if not ({0.0, 0.5} <= set(w.columns)):
            continue
        d = w[0.5] - w[0.0]
        print(f"  {m}: DiD={d.mean():+.3f} ± {d.std():.3f}  pos={int((d>0).sum())}/{len(d)}")

    # vs Phase-2 standalone refs
    p2_0 = _load_tag("nlres_p2_rstar_g0_refs")
    p2_5 = _load_tag("nlres_p2_rstar_g0.5_refs")
    if p2_0.empty or p2_5.empty:
        print("\nPhase-2 refs missing; skip native contrast")
        return
    n0 = _greedy_by_method(p2_0, [])
    n5 = _greedy_by_method(p2_5, [])
    n0["gamma"] = 0.0
    n5["gamma"] = 0.5
    native = pd.concat([n0, n5], ignore_index=True)
    print("\n=== Phase-2 standalone levels ===")
    print(native.pivot_table(index="method", columns="gamma", values="greedy", aggfunc="mean").to_string())

    # paired Δ at each γ for matching base names
    print("\n=== FT − native (same seed), greedy pt ===")
    for base in ("causecap_c_r000", "causecap_t_r000", "blob_l10_nq"):
        ft_m, nat_m = f"{base}_drft", base
        for g in (0.0, 0.5):
            ft = long[(long.method == ft_m) & (long.gamma == g)].set_index("seed")["greedy"]
            nat = native[(native.method == nat_m) & (native.gamma == g)].set_index("seed")["greedy"]
            common = sorted(set(ft.index) & set(nat.index))
            if not common:
                continue
            d = ft.loc[common] - nat.loc[common]
            print(f"  {base} γ={g}: Δ={d.mean():+.3f} ± {d.std():.3f}  "
                  f"FT={ft.loc[common].mean():.3f} native={nat.loc[common].mean():.3f} n={len(common)}")

    out = ME / "phase2b_drft"
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "drft_greedy_long.csv", index=False)
    print(f"\nwrote {out / 'drft_greedy_long.csv'}")


if __name__ == "__main__":
    main()
