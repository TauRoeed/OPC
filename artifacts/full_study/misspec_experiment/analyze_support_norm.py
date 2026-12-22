#!/usr/bin/env python3
"""Compare C2 support-norm Phase-0a vs full and C3."""
from __future__ import annotations

import argparse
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
    if not frames:
        raise SystemExit(f"no oracles under {root}")
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["dataset", "bias", "seed", "kind", "gamma"], keep="last"
    )


def _rstar_at(df: pd.DataFrame, label: str, gamma: float = 0.5) -> pd.DataFrame:
    rows = []
    for ds, sub in df.groupby("dataset"):
        base = sub[(sub.kind == "none") & (sub.gamma == 0)].set_index("seed")
        m = sub[(sub.kind == "rstar") & np.isclose(sub.gamma, gamma)].set_index("seed")
        seeds = sorted(set(m.index) & set(base.index))
        if not seeds:
            continue
        ddp = 100 * (m.loc[seeds, "delta_proj"] - base.loc[seeds, "delta_proj"])
        drift = 100 * (m.loc[seeds, "V_logger"] - base.loc[seeds, "V_logger"]).abs()
        rows.append(dict(
            catalog=label, dataset=ds, gamma=float(gamma),
            ddp_mean=float(ddp.mean()), ddp_min=float(ddp.min()),
            drift_max=float(drift.max()),
            G2=bool((ddp >= 2.5).all()), G4=bool((drift <= 1.0).all()),
        ))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1766)
    args = ap.parse_args()
    k = int(args.k)
    root = ME / "phase0a_support_norm" / f"k{k}"

    full = _load(ME / "phase0a_multids")
    ml = pd.read_csv(ME / "phase0a" / "phase0a_oracles.csv")
    full = pd.concat([full, ml[ml.bias == "high"]], ignore_index=True)
    camp = _load(root)

    a = _rstar_at(full, "full")
    b = _rstar_at(camp, f"support_k{k}")
    both = pd.concat([a, b], ignore_index=True)
    both.to_csv(root / "full_vs_support_rstar.csv", index=False)
    print(both.sort_values(["dataset", "catalog"]).to_string(index=False))

    decisions = {}
    for ds in sorted(set(both.dataset)):
        f = both[(both.dataset == ds) & (both.catalog == "full")]
        s = both[(both.dataset == ds) & (both.catalog == f"support_k{k}")]
        if f.empty or s.empty:
            continue
        decisions[ds] = dict(
            full_ddp=float(f.ddp_mean.iloc[0]), support_ddp=float(s.ddp_mean.iloc[0]),
            delta=float(s.ddp_mean.iloc[0] - f.ddp_mean.iloc[0]),
            drift_max=float(s.drift_max.iloc[0]),
            G2=bool(s.G2.iloc[0]), G4=bool(s.G4.iloc[0]),
        )
        print(
            f"  {ds}: full={f.ddp_mean.iloc[0]:.2f} → support={s.ddp_mean.iloc[0]:.2f} "
            f"(Δ={s.ddp_mean.iloc[0]-f.ddp_mean.iloc[0]:+.2f}) drift_max={s.drift_max.iloc[0]:.2f} "
            f"G2={bool(s.G2.iloc[0])} G4={bool(s.G4.iloc[0])}"
        )

    gpath = root / "phase0a_gates_by_dataset.json"
    passers = list(json.loads(gpath.read_text()).get("passers") or []) if gpath.exists() else []
    anime = decisions.get("anime", {})
    ml_d = decisions.get("ml", {})
    s1 = bool(anime.get("support_ddp", 0) >= 5.0 or anime.get("delta", 0) >= 2.0)
    s2 = bool(anime.get("G4", False))
    s3 = any(ds in passers for ds in ("anime", "kuairand", "kuairec"))
    s4 = abs(ml_d.get("support_ddp", 99) - ml_d.get("full_ddp", 0)) <= 1.5 if ml_d else False
    adopt = bool(((s1 and s2) or s3) and s4)
    verdict = dict(k=k, S1=s1, S2=s2, S3=s3, S4=s4, adopt_C2=adopt, passers=passers, per_dataset=decisions)
    (root / "c2_decision.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))
    print("ADOPT C2" if adopt else "FAIL C2")


if __name__ == "__main__":
    main()
