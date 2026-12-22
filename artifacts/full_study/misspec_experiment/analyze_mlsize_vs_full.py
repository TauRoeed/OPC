#!/usr/bin/env python3
"""Compare full-catalog vs ML-sized subsample Phase-0a oracles."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ME = Path("artifacts/full_study/misspec_experiment")


def _load(root: Path) -> pd.DataFrame:
    frames = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and (sub / "phase0a_oracles.csv").exists():
            frames.append(pd.read_csv(sub / "phase0a_oracles.csv"))
    merged = root / "phase0a_oracles_merged.csv"
    if merged.exists():
        frames.append(pd.read_csv(merged))
    if not frames:
        raise SystemExit(f"no oracles under {root}")
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["dataset", "bias", "seed", "kind", "gamma"], keep="last"
    )


def _rstar_summary(df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for ds, sub in df.groupby("dataset"):
        base = sub[(sub.kind == "none") & (sub.gamma == 0)].set_index("seed")
        for g, gdf in sub[sub.kind == "rstar"].groupby("gamma"):
            m = gdf.set_index("seed")
            seeds = sorted(set(m.index) & set(base.index))
            ddp = 100 * (m.loc[seeds, "delta_proj"] - base.loc[seeds, "delta_proj"])
            drift = 100 * (m.loc[seeds, "V_logger"] - base.loc[seeds, "V_logger"]).abs()
            rows.append(
                dict(
                    catalog=label,
                    dataset=ds,
                    gamma=float(g),
                    ddp_mean=float(ddp.mean()),
                    ddp_min=float(ddp.min()),
                    drift_max=float(drift.max()),
                    flip=float(m.loc[seeds, "flip_rate"].mean()),
                    ESS=float(base.loc[seeds, "ESS"].mean()),
                    G2=bool((ddp >= 2.5).all()),
                    G4=bool((drift <= 1.0).all()),
                )
            )
    return pd.DataFrame(rows)


def main() -> None:
    full = _load(ME / "phase0a_multids")
    # ml full from original phase0a
    ml = pd.read_csv(ME / "phase0a" / "phase0a_oracles.csv")
    ml = ml[ml.bias == "high"]
    full = pd.concat([full, ml], ignore_index=True)
    sub = _load(ME / "phase0a_mlsize")

    a = _rstar_summary(full, "full")
    b = _rstar_summary(sub, "mlsize")
    both = pd.concat([a, b], ignore_index=True)
    out = ME / "phase0a_mlsize"
    out.mkdir(parents=True, exist_ok=True)
    both.to_csv(out / "full_vs_mlsize_rstar.csv", index=False)

    print("=== R* full vs ML-sized subsample ===")
    key = both[both.gamma.isin([0.5, 0.6])]
    print(
        key.sort_values(["dataset", "gamma", "catalog"])[
            ["dataset", "gamma", "catalog", "ddp_mean", "ddp_min", "drift_max", "ESS", "G2", "G4", "flip"]
        ].to_string(index=False)
    )

    # gate json if present
    gpath = out / "phase0a_gates_by_dataset.json"
    if gpath.exists():
        g = json.loads(gpath.read_text())
        print("\nmlsize passers:", g.get("passers"))
        print("mlsize gamma_star:", g.get("gamma_star_by_ds"))

    # delta ddp (mlsize - full) at 0.5
    print("\n=== Δ ddp_mean (mlsize − full) at γ=0.5 ===")
    for ds in sorted(set(both.dataset)):
        f = both[(both.dataset == ds) & (both.catalog == "full") & np.isclose(both.gamma, 0.5)]
        s = both[(both.dataset == ds) & (both.catalog == "mlsize") & np.isclose(both.gamma, 0.5)]
        if f.empty or s.empty:
            continue
        print(
            f"  {ds}: full={f.ddp_mean.iloc[0]:.2f} → mlsize={s.ddp_mean.iloc[0]:.2f} "
            f"(Δ={s.ddp_mean.iloc[0]-f.ddp_mean.iloc[0]:+.2f}); "
            f"ESS {f.ESS.iloc[0]:.1f}→{s.ESS.iloc[0]:.1f}"
        )


if __name__ == "__main__":
    main()
