#!/usr/bin/env python3
"""Compare dense-head / dense_mlsize Phase-0a vs full and random mlsize."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ME = Path("artifacts/full_study/misspec_experiment")


def _load(root: Path) -> pd.DataFrame:
    frames = []
    for sub in sorted(root.iterdir()) if root.exists() else []:
        if sub.is_dir() and (sub / "phase0a_oracles.csv").exists():
            frames.append(pd.read_csv(sub / "phase0a_oracles.csv"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["dataset", "bias", "seed", "kind", "gamma"], keep="last"
    )


def _ddp_table(df: pd.DataFrame, label: str, gamma: float = 0.5) -> pd.DataFrame:
    rows = []
    if df.empty:
        return pd.DataFrame()
    for ds, sub in df.groupby("dataset"):
        base = sub[(sub.kind == "none") & (sub.gamma == 0)].set_index("seed")
        m = sub[(sub.kind == "rstar") & np.isclose(sub.gamma, gamma)].set_index("seed")
        seeds = sorted(set(base.index) & set(m.index))
        if not seeds:
            continue
        ddp = 100 * (m.loc[seeds, "delta_proj"] - base.loc[seeds, "delta_proj"])
        drift = 100 * (m.loc[seeds, "V_logger"] - base.loc[seeds, "V_logger"]).abs()
        rows.append(dict(
            catalog=label, dataset=ds, gamma=gamma,
            ddp_mean=float(ddp.mean()), ddp_min=float(ddp.min()),
            drift_max=float(drift.max()),
            G2=bool((ddp >= 2.5).all()), G4=bool((drift <= 1.0).all()),
            n=len(seeds),
        ))
    return pd.DataFrame(rows)


def main() -> None:
    full = _load(ME / "phase0a_multids")
    ml = pd.read_csv(ME / "phase0a" / "phase0a_oracles.csv")
    full = pd.concat([full, ml[ml.bias == "high"]], ignore_index=True)
    rnd = _load(ME / "phase0a_mlsize")
    dense = _load(ME / "phase0a_dense" / "dense_mlsize")
    head = _load(ME / "phase0a_dense" / "head650")

    parts = [
        _ddp_table(full, "full"),
        _ddp_table(rnd, "mlsize_random"),
        _ddp_table(dense, "dense_mlsize"),
        _ddp_table(head, "head650"),
    ]
    both = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    out = ME / "phase0a_dense"
    out.mkdir(parents=True, exist_ok=True)
    both.to_csv(out / "compare_rstar_g0.5.csv", index=False)
    print(both.sort_values(["dataset", "catalog"]).to_string(index=False))

    # gates
    passers = {}
    for tag in ("dense_mlsize", "head650"):
        gpath = out / tag / "phase0a_gates_by_dataset.json"
        if gpath.exists():
            passers[tag] = json.loads(gpath.read_text()).get("passers") or []
            print(f"passers[{tag}]", passers[tag])

    # decisions D1–D3
    def get(cat, ds):
        r = both[(both.catalog == cat) & (both.dataset == ds)]
        return None if r.empty else r.iloc[0]

    anime_full = get("full", "anime")
    anime_rnd = get("mlsize_random", "anime")
    anime_d = get("dense_mlsize", "anime")
    anime_h = get("head650", "anime")
    ml_full = get("full", "ml")
    if ml_full is None:
        ml_full = get("mlsize_random", "ml")

    d1 = False
    if anime_d is not None:
        d1 = bool(anime_d.ddp_mean >= 5.0 or (
            anime_rnd is not None and anime_d.ddp_mean >= anime_rnd.ddp_mean - 0.5))
    d2 = bool(anime_h is not None and anime_h.ddp_mean >= 5.0 and anime_h.drift_max <= 1.0)
    d3 = True
    for cat in ("dense_mlsize", "head650"):
        m = get(cat, "ml")
        if m is None or ml_full is None:
            continue
        if abs(float(m.ddp_mean) - float(ml_full.ddp_mean)) > 1.5:
            d3 = False
    # Prefer dense_mlsize if D1; head650 alone only if D2∧D3
    adopt = bool(d3 and (d1 or d2))
    preferred = "dense_mlsize" if d1 and d3 else ("head650" if d2 and d3 else None)
    verdict = dict(
        D1_dense_mlsize=d1, D2_head650=d2, D3_ml_sanity=d3, adopt=adopt,
        preferred=preferred, passers=passers,
    )
    (out / "dense_decision.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))
    print("ADOPT dense-head" if adopt else "FAIL dense-head axis")


if __name__ == "__main__":
    main()
