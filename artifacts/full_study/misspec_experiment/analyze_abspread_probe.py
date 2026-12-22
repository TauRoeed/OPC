#!/usr/bin/env python3
"""Compare fractional vs absolute-spread Phase-0a gates; emit A1/A2 decision."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def _load(root: Path) -> pd.DataFrame:
    frames = []
    for sub in sorted(root.iterdir()) if root.exists() else []:
        if sub.is_dir() and (sub / "phase0a_oracles.csv").exists():
            frames.append(pd.read_csv(sub / "phase0a_oracles.csv"))
    flat = root / "phase0a_oracles.csv"
    if flat.exists():
        frames.append(pd.read_csv(flat))
    if not frames:
        raise SystemExit(f"no oracles under {root}")
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["dataset", "bias", "seed", "kind", "gamma"], keep="last"
    )


def _cell_table(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    sub = df[df["dataset"] == dataset]
    base = sub[(sub["kind"] == "none") & (sub["gamma"] == 0)].set_index("seed")
    rows = []
    for g, gdf in sub[sub["kind"] == "rstar"].groupby("gamma"):
        m = gdf.set_index("seed")
        ddp = 100.0 * (m["delta_proj"] - base["delta_proj"])
        drift = 100.0 * (m["V_logger"] - base["V_logger"]).abs()
        rows.append(
            dict(
                gamma=float(g),
                flip_min=float(m["flip_rate"].min()),
                ddp_min=float(ddp.min()),
                ddp_mean=float(ddp.mean()),
                drift_max=float(drift.max()),
                drift_mean=float(drift.mean()),
                ess_mean=float(m["ESS"].mean()) if "ESS" in m else None,
                G1=bool((m["flip_rate"] >= 0.20).all()),
                G2=bool((ddp >= 2.5).all()),
                G3=bool((100.0 * m["headroom_val"] >= 9.0).all()),
                G4=bool((drift <= 1.0).all()),
            )
        )
    return pd.DataFrame(rows).sort_values("gamma")


def main() -> None:
    root = Path("artifacts/full_study/misspec_experiment")
    frac = _load(root / "phase0a_multids")
    absp = _load(root / "phase0a_abspread")
    gates = json.loads((root / "phase0a_abspread" / "phase0a_gates_by_dataset.json").read_text())

    print("=== Absolute-spread Phase-0a decision ===")
    print(f"passers: {gates.get('passers')}")
    print(f"gamma_star: {gates.get('gamma_star_by_ds')}")
    a1 = bool(gates.get("passers"))
    print(f"A1 (>=1 passer): {'PASS' if a1 else 'FAIL'}")

    for ds in ("kuairec", "kuairand"):
        print(f"\n--- {ds} fractional vs absolute (rstar) ---")
        f = _cell_table(frac, ds).assign(spread="fractional")
        a = _cell_table(absp, ds).assign(spread="absolute")
        both = pd.concat([f, a], ignore_index=True)
        cols = ["spread", "gamma", "ddp_min", "ddp_mean", "drift_max", "flip_min", "ess_mean", "G1", "G2", "G3", "G4"]
        print(both[cols].to_string(index=False))

    out = {
        "A1": a1,
        "passers": gates.get("passers"),
        "gamma_star_by_ds": gates.get("gamma_star_by_ds"),
        "recommendation": "run_lean_models" if a1 else "stop_keep_fractional_default",
    }
    (root / "phase0a_abspread" / "probe_decision.json").write_text(json.dumps(out, indent=2))
    print("\nWrote phase0a_abspread/probe_decision.json")
    print("DECISION=" + out["recommendation"])


if __name__ == "__main__":
    main()
