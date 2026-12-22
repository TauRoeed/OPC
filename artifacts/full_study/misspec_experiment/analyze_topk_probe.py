#!/usr/bin/env python3
"""Compare full-catalog vs top-K Phase-0a (PROTOCOL_DRAFT_topk_candidates.md)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ME = Path("artifacts/full_study/misspec_experiment")


def _load_full() -> pd.DataFrame:
    frames = []
    ml = ME / "phase0a" / "phase0a_oracles.csv"
    if ml.exists():
        frames.append(pd.read_csv(ml).assign(catalog="full", candidate_topk=np.nan))
    multi = ME / "phase0a_multids"
    if multi.exists():
        for sub in multi.iterdir():
            p = sub / "phase0a_oracles.csv"
            if p.exists():
                frames.append(pd.read_csv(p).assign(catalog="full", candidate_topk=np.nan))
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["dataset", "bias", "seed", "kind", "gamma"], keep="last"
    )


def _load_topk() -> pd.DataFrame:
    root = ME / "phase0a_topk"
    frames = []
    for kdir in sorted(root.glob("k*")):
        k = int(kdir.name[1:])
        for sub in kdir.iterdir():
            p = sub / "phase0a_oracles.csv"
            if p.exists():
                frames.append(pd.read_csv(p).assign(catalog=f"topk{k}", candidate_topk=k))
    if not frames:
        raise SystemExit(f"no topk oracles under {root}")
    return pd.concat(frames, ignore_index=True)


def _rstar(df: pd.DataFrame, catalog: str) -> pd.DataFrame:
    rows = []
    for ds, sub in df.groupby("dataset"):
        base = sub[(sub.kind == "none") & (sub.gamma == 0)].set_index("seed")
        for g, gdf in sub[sub.kind == "rstar"].groupby("gamma"):
            m = gdf.set_index("seed")
            seeds = sorted(set(m.index) & set(base.index))
            if not seeds:
                continue
            ddp = 100 * (m.loc[seeds, "delta_proj"] - base.loc[seeds, "delta_proj"])
            drift = 100 * (m.loc[seeds, "V_logger"] - base.loc[seeds, "V_logger"]).abs()
            rows.append(dict(
                catalog=catalog, dataset=ds, gamma=float(g),
                ddp_mean=float(ddp.mean()), ddp_min=float(ddp.min()),
                drift_max=float(drift.max()), flip=float(m.loc[seeds, "flip_rate"].mean()),
                ESS=float(base.loc[seeds, "ESS"].mean()) if "ESS" in base else float("nan"),
                G2=bool((ddp >= 2.5).all()), G4=bool((drift <= 1.0).all()),
            ))
    return pd.DataFrame(rows)


def main() -> None:
    full = _load_full()
    full = full[full.bias == "high"] if "bias" in full.columns else full
    top = _load_topk()
    a = _rstar(full, "full")
    parts = [a]
    for k, sub in top.groupby("candidate_topk"):
        parts.append(_rstar(sub, f"topk{int(k)}"))
    both = pd.concat(parts, ignore_index=True)
    out = ME / "phase0a_topk"
    out.mkdir(parents=True, exist_ok=True)
    both.to_csv(out / "full_vs_topk_rstar.csv", index=False)

    print("=== R* full vs top-K @ γ∈{0.5,0.6} ===")
    key = both[both.gamma.isin([0.5, 0.6])]
    print(key.sort_values(["dataset", "gamma", "catalog"])[
        ["dataset", "gamma", "catalog", "ddp_mean", "ddp_min", "drift_max", "ESS", "G2", "G4", "flip"]
    ].to_string(index=False))

    print("\n=== Δ ddp_mean (topk − full) at γ=0.5 ===")
    decisions = {"T1_anime": False, "T2_unlock": False, "T3_ml_ok": False}
    for ds in sorted(set(both.dataset)):
        f = both[(both.dataset == ds) & (both.catalog == "full") & np.isclose(both.gamma, 0.5)]
        if f.empty:
            continue
        for cat in sorted(c for c in both.catalog.unique() if str(c).startswith("topk")):
            s = both[(both.dataset == ds) & (both.catalog == cat) & np.isclose(both.gamma, 0.5)]
            if s.empty:
                continue
            dlt = s.ddp_mean.iloc[0] - f.ddp_mean.iloc[0]
            print(f"  {ds} {cat}: {f.ddp_mean.iloc[0]:.2f} → {s.ddp_mean.iloc[0]:.2f} (Δ={dlt:+.2f}); "
                  f"G2 {f.G2.iloc[0]}→{s.G2.iloc[0]} G4 {f.G4.iloc[0]}→{s.G4.iloc[0]}")
            if ds == "anime" and (s.ddp_mean.iloc[0] >= 5.0 or dlt >= 2.0):
                decisions["T1_anime"] = True
            if ds in ("kuairand", "kuairec") and s.G2.iloc[0] and s.G4.iloc[0]:
                decisions["T2_unlock"] = True
            if ds == "ml" and abs(dlt) <= 1.5:
                decisions["T3_ml_ok"] = True

    decisions["verdict"] = (
        "H3_SUPPORT" if (decisions["T1_anime"] or decisions["T2_unlock"]) and decisions["T3_ml_ok"]
        else "H3_FAIL_OR_MIXED"
    )
    print("\nDecision:", json.dumps(decisions, indent=2))
    (out / "topk_decision.json").write_text(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main()
