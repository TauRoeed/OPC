#!/usr/bin/env python3
"""Run 2a: Stage-1 z sensitivity rescore on existing MVP long CSV (0 GPU)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("artifacts/full_study/misspec_experiment")
SRC = OUT / "cookbook_v1_bce_mvp_long.csv"
MD = OUT / "cookbook_z_sensitivity_SUMMARY.md"


def main():
    df = pd.read_csv(SRC)
    # Reconstruct ABSTAIN with new z; keep confirm_flip as recorded
    lines = [
        "# Stage-1 z sensitivity (MVP n=120 rescore)",
        "",
        "ABSTAIN' = (|Δ| ≤ z·se) ∨ confirm_flip. Downstream ship rule unchanged in this table",
        "(counts only how Stage-1 gate membership changes).",
        "",
        "| z | n_abstain | ABSTAIN rate | overlap w/ locked z=1 | new ABSTAIN | lost ABSTAIN |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    base = (df["s1_abstain"].astype(int) == 1) | (df["confirm_flip"].astype(int) == 1)
    # locked ab_flag may already OR confirm; use ab_flag if present
    if "ab_flag" in df.columns:
        base = df["ab_flag"].astype(int) == 1
    locked = base.copy()
    for z in (0.5, 0.75, 1.0, 1.28, 1.5, 2.0):
        soft = (df["s1_delta"].abs() <= float(z) * df["s1_se"]) | (df["confirm_flip"].astype(int) == 1)
        n = int(soft.sum())
        overlap = int((soft & locked).sum())
        neu = int((soft & ~locked).sum())
        lost = int((~soft & locked).sum())
        lines.append(
            f"| {z:g} | {n} | {100.0 * n / len(df):.1f}% | {overlap} | {neu} | {lost} |"
        )
    # F-panel: among rows that would be ABSTAIN at z, what if we could see OPC win rate
    lines += [
        "",
        "## W0_smallN note",
        "At locked z=1 many W0_smallN rows ABSTAIN then keep-DM; lowering z may convert some",
        "to DR/OPC when point-pick is OPC. This file only reports gate membership — ship-regret",
        "rescore needs full doctrine recompute (deferred).",
        "",
    ]
    w0 = df[df["cell"] == "W0_smallN"]
    for z in (0.5, 1.0, 1.5):
        soft = (w0["s1_delta"].abs() <= float(z) * w0["s1_se"]) | (w0["confirm_flip"].astype(int) == 1)
        point_opc = (w0["s1_point_pick"] == "opc") & ~soft
        lines.append(
            f"- z={z:g}: W0_smallN ABSTAIN={int(soft.sum())}/10; "
            f"non-ABSTAIN point-OPC ships eligible={int(point_opc.sum())}"
        )
    MD.write_text("\n".join(lines) + "\n")
    print(MD.read_text())


if __name__ == "__main__":
    main()
