#!/usr/bin/env python3
"""Merge per-dataset Phase-0a CSVs and score G1–G5 independently per dataset.

The stock misspec_phase0a._evaluate_gates requires *all* datasets in the table
to pass together; for multi-ds replication we want per-dataset GO/NO-GO.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse gate thresholds from training.misspec_phase0a
sys.path.insert(0, "/app" if Path("/app").exists() else str(Path(__file__).resolve().parents[3]))
from training.misspec_phase0a import _evaluate_gates  # noqa: E402


def _load_oracles(root: Path) -> pd.DataFrame:
    frames = []
    # Flat layout (legacy sequential)
    flat = root / "phase0a_oracles.csv"
    if flat.exists() and flat.stat().st_size > 0:
        frames.append(pd.read_csv(flat))
    # Per-dataset layout
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        p = sub / "phase0a_oracles.csv"
        if p.exists() and p.stat().st_size > 0:
            frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit(f"No oracles CSVs under {root}")
    df = pd.concat(frames, ignore_index=True)
    # Dedup by cell key (prefer later / longer rows if any)
    key = ["dataset", "bias", "seed", "kind", "gamma"]
    df = df.drop_duplicates(subset=key, keep="last")
    return df.sort_values(key).reset_index(drop=True)


def _gates_for_dataset(df: pd.DataFrame, dataset: str) -> dict:
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return {"dataset": dataset, "abort": True, "reason": "empty"}
    gates = _evaluate_gates(sub)
    gates["dataset"] = dataset
    # Also expose a compact pass table
    compact = []
    for kb, entry in gates.get("by_kind_bias", {}).items():
        for g in entry.get("gammas", []):
            compact.append(
                dict(
                    dataset=dataset,
                    kind_bias=kb,
                    gamma=g["gamma"],
                    G1=g["G1_flip"],
                    G2=g["G2_delta_proj"],
                    G3=g["G3_headroom"],
                    G4=g["G4"],
                    mean_ddp=g["mean_ddp"],
                    min_ddp=g["min_ddp"],
                    mean_flip=g["mean_flip"],
                    mean_headroom=g["mean_headroom"],
                    n=g["n"],
                )
            )
    gates["compact"] = compact
    rec = gates.get("recommendation")
    gates["go"] = bool(rec and rec.get("pass_gates"))
    gates["gamma_star"] = (rec or {}).get("gamma_star")
    return gates


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="phase0a_multids root")
    ap.add_argument("--out", required=True, help="where to write merged CSV + gates")
    args = ap.parse_args(argv)
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = _load_oracles(root)
    df.to_csv(out / "phase0a_oracles_merged.csv", index=False)

    datasets = sorted(df["dataset"].unique())
    expected_cells = None
    # Heuristic completeness: for each ds, need baseline + (n_gamma>0)*(n_kinds)*n_seeds*n_bias
    by_ds = {}
    for ds in datasets:
        g = _gates_for_dataset(df, ds)
        by_ds[ds] = g
        n = int((df["dataset"] == ds).sum())
        print(f"[{ds}] n_rows={n} go={g['go']} gamma_star={g['gamma_star']} abort={g.get('abort')}")
        if g.get("recommendation"):
            print(f"  rec: {json.dumps({k: g['recommendation'][k] for k in ('kind','bias','gamma_star','pass_gates','G5_nc1') if k in g['recommendation']}, default=str)}")
        for c in g.get("compact", []):
            if c["kind_bias"].startswith("rstar"):
                flags = "".join(
                    ("Y" if c[k] else ".") for k in ("G1", "G2", "G3", "G4")
                )
                print(f"  rstar γ={c['gamma']}: {flags}  ddp_mean={c['mean_ddp']:.2f} ddp_min={c['min_ddp']:.2f} flip={c['mean_flip']:.3f} head={c['mean_headroom']:.1f}")

    summary = {
        "protocol": "misspec-DR-v1-multids",
        "n_rows": int(len(df)),
        "datasets": datasets,
        "by_dataset": by_ds,
        "passers": [ds for ds, g in by_ds.items() if g.get("go")],
        "gamma_star_by_ds": {ds: g.get("gamma_star") for ds, g in by_ds.items()},
    }
    (out / "phase0a_gates_by_dataset.json").write_text(json.dumps(summary, indent=2, default=str))

    # Machine-readable passers line for shell launchers
    passers = summary["passers"]
    print("PASSERS=" + " ".join(passers))
    print("GAMMA_STAR=" + json.dumps(summary["gamma_star_by_ds"]))
    if not passers:
        print("NO_PASSERS")


if __name__ == "__main__":
    main()
