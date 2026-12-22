#!/usr/bin/env python3
"""Compare C3 catalog-amp Phase-0a vs full (unamplified) and mlsize."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ME = Path("artifacts/full_study/misspec_experiment")

# catalog sizes for amp display
_CATALOG_NA = {"ml": 3533, "anime": 10803, "kuairand": 7579, "kuairec": 10611}
_REF_NA = 3533


def _amp_for(mode: str, ds: str) -> float:
    nA = float(_CATALOG_NA.get(ds, _REF_NA))
    if mode == "sqrt_na":
        return float(np.sqrt(nA / _REF_NA))
    if mode == "na_025":
        return float((nA / _REF_NA) ** 0.25)
    if mode == "log_na":
        return float(np.sqrt(np.log(nA) / np.log(_REF_NA)))
    return float("nan")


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
                    ESS=float(base.loc[seeds, "ESS"].mean()) if "ESS" in base.columns else float("nan"),
                    G2=bool((ddp >= 2.5).all()),
                    G4=bool((drift <= 1.0).all()),
                )
            )
    return pd.DataFrame(rows)


def _nc1_at(df: pd.DataFrame, gamma: float) -> pd.DataFrame:
    rows = []
    for ds, sub in df.groupby("dataset"):
        base = sub[(sub.kind == "none") & (sub.gamma == 0)].set_index("seed")
        m = sub[(sub.kind == "nc1") & np.isclose(sub.gamma, gamma)].set_index("seed")
        if m.empty or base.empty:
            continue
        seeds = sorted(set(m.index) & set(base.index))
        ddp = 100 * (m.loc[seeds, "delta_proj"] - base.loc[seeds, "delta_proj"])
        rows.append(dict(dataset=ds, gamma=float(gamma),
                         nc1_ddp_mean=float(ddp.mean()), nc1_ddp_maxabs=float(ddp.abs().max()),
                         G5=bool((ddp.abs() <= 0.5).all())))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sqrt_na")
    args = ap.parse_args()
    mode = str(args.mode)
    camp_root = ME / "phase0a_catalog_amp" / mode

    full = _load(ME / "phase0a_multids")
    ml = pd.read_csv(ME / "phase0a" / "phase0a_oracles.csv")
    ml = ml[ml.bias == "high"]
    full = pd.concat([full, ml], ignore_index=True)
    camp = _load(camp_root)

    a = _rstar_summary(full, "full")
    b = _rstar_summary(camp, f"camp_{mode}")
    both = pd.concat([a, b], ignore_index=True)
    out = camp_root
    out.mkdir(parents=True, exist_ok=True)
    both.to_csv(out / "full_vs_camp_rstar.csv", index=False)

    print(f"=== R* full vs catalog_amp mode={mode} ===")
    key = both[both.gamma.isin([0.5, 0.6])]
    print(
        key.sort_values(["dataset", "gamma", "catalog"])[
            ["dataset", "gamma", "catalog", "ddp_mean", "ddp_min", "drift_max", "ESS", "G2", "G4", "flip"]
        ].to_string(index=False)
    )

    print(f"\n=== Δ ddp_mean (camp − full) at γ=0.5  [amp mode={mode}] ===")
    decisions = {}
    for ds in sorted(set(both.dataset)):
        f = both[(both.dataset == ds) & (both.catalog == "full") & np.isclose(both.gamma, 0.5)]
        s = both[(both.dataset == ds) & (both.catalog == f"camp_{mode}") & np.isclose(both.gamma, 0.5)]
        if f.empty or s.empty:
            continue
        delta = float(s.ddp_mean.iloc[0] - f.ddp_mean.iloc[0])
        amp = _amp_for(mode, ds)
        print(
            f"  {ds}: full={f.ddp_mean.iloc[0]:.2f} → camp={s.ddp_mean.iloc[0]:.2f} "
            f"(Δ={delta:+.2f}); amp≈{amp:.3f}; G2 {bool(f.G2.iloc[0])}→{bool(s.G2.iloc[0])}"
        )
        decisions[ds] = dict(
            full_ddp=float(f.ddp_mean.iloc[0]), camp_ddp=float(s.ddp_mean.iloc[0]),
            delta=delta, amp=amp,
            G2_full=bool(f.G2.iloc[0]), G2_camp=bool(s.G2.iloc[0]),
        )

    gpath = out / "phase0a_gates_by_dataset.json"
    passers = []
    if gpath.exists():
        g = json.loads(gpath.read_text())
        passers = list(g.get("passers") or [])
        print("\ncamp passers:", passers)
        print("camp gamma_star:", g.get("gamma_star_by_ds"))

    # A1–A4
    anime = decisions.get("anime", {})
    ml_d = decisions.get("ml", {})
    a1 = bool(
        anime.get("camp_ddp", 0) >= 5.0
        or anime.get("delta", 0) >= 2.0
    )
    a2 = any(ds in passers for ds in ("kuairand", "kuairec"))
    a3 = abs(ml_d.get("camp_ddp", 99) - ml_d.get("full_ddp", 0)) <= 1.5 if ml_d else False

    # NC1 at 0.5 (and at any passer gamma_star if present)
    nc1 = _nc1_at(camp, 0.5)
    print("\n=== NC1 |ddp| at γ=0.5 (camp) ===")
    if not nc1.empty:
        print(nc1.to_string(index=False))
    a4 = bool(nc1["G5"].all()) if not nc1.empty else False

    adopt = bool((a1 or a2) and a3 and a4)
    verdict = {
        "mode": mode,
        "A1_anime_gap": a1,
        "A2_kuai_unlock": a2,
        "A3_ml_sanity": a3,
        "A4_nc1_null": a4,
        "adopt_C3": adopt,
        "passers": passers,
        "per_dataset": decisions,
    }
    (out / "c3_decision.json").write_text(json.dumps(verdict, indent=2))
    print("\n=== C3 decision ===")
    print(json.dumps(verdict, indent=2))
    if adopt:
        print("ADOPT")
    elif mode == "sqrt_na":
        print("FAIL — try na_025 or move to C2")
    else:
        print("FAIL — move to C2 (φ SD on logging support)")


if __name__ == "__main__":
    main()
