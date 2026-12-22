#!/usr/bin/env python3
"""Tier-0: BLOB selection-swap (val NLL vs val DR-LB) + CausE oracle selection ceiling.

Uses existing Phase-2 refs trials CSVs — no GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("artifacts/full_study")
OUT = Path("artifacts/full_study/misspec_experiment/phase2b_tier0")


def _find_trials(tag: str, method_prefix: str) -> list[Path]:
    base = ROOT / f"run_{tag}"
    if not base.exists():
        return []
    return sorted(base.glob(f"**/{method_prefix}*_trials.csv"))


def _pick(df: pd.DataFrame, score_col: str, maximize: bool) -> pd.Series | None:
    if score_col not in df.columns or df[score_col].isna().all():
        return None
    s = df[score_col]
    idx = s.idxmax() if maximize else s.idxmin()
    return df.loc[idx]


def blob_selection_swap(gammas=(0.0, 0.5)) -> pd.DataFrame:
    rows = []
    for g in gammas:
        tag = f"nlres_p2_rstar_g{g}_refs" if g != 0.0 else "nlres_p2_rstar_g0_refs"
        # also try g without trailing
        tag = f"nlres_p2_rstar_g{g}_refs".replace("g0.0", "g0")
        paths = _find_trials(tag, "blob")
        if not paths:
            # alternate naming
            for alt in (f"nlres_p2_rstar_g{g}_refs", f"nlres_p2_rstar_g{g}"):
                paths = _find_trials(alt, "blob")
                if paths:
                    tag = alt
                    break
        for p in paths:
            df = pd.read_csv(p)
            # infer seed from path
            seed = None
            for part in p.parts:
                if part.startswith("seed=") or "__seed=" in part:
                    seed = int(part.split("seed=")[-1].split("__")[0])
            # value columns
            val_col = None
            for c in ("actual_reward_selected", "policy_rewards_greedy", "value_greedy"):
                if c in df.columns:
                    val_col = c
                    break
            nll_col = next((c for c in ("val_nll", "best_val_nll", "nll") if c in df.columns), None)
            dr_col = next(
                (c for c in ("val_dr_greedy_low", "val_dr_greedy", "dr_lb", "selection_val_score") if c in df.columns),
                None,
            )
            if val_col is None or (nll_col is None and dr_col is None):
                rows.append(dict(tag=tag, path=str(p), seed=seed, status="missing_cols",
                                 cols=list(df.columns)[:20]))
                continue
            by_nll = _pick(df, nll_col, maximize=False) if nll_col else None
            by_dr = _pick(df, dr_col, maximize=True) if dr_col else None
            v_nll = float(by_nll[val_col]) if by_nll is not None else np.nan
            v_dr = float(by_dr[val_col]) if by_dr is not None else np.nan
            rows.append(
                dict(
                    tag=tag,
                    gamma=g,
                    seed=seed,
                    method="blob",
                    nll_col=nll_col,
                    dr_col=dr_col,
                    val_col=val_col,
                    V_by_nll=v_nll,
                    V_by_dr=v_dr,
                    delta_pt=100.0 * (v_dr - v_nll) if np.isfinite(v_dr) and np.isfinite(v_nll) else np.nan,
                    n_trials=len(df),
                )
            )
    return pd.DataFrame(rows)


def cause_oracle_ceiling(gammas=(0.0, 0.5)) -> pd.DataFrame:
    rows = []
    for g in gammas:
        tag = f"nlres_p2_rstar_g{g}_refs".replace("g0.0", "g0")
        for prefix in ("cause", "caus"):
            paths = _find_trials(tag, prefix)
            if paths:
                break
        else:
            paths = []
        for p in paths:
            df = pd.read_csv(p)
            seed = None
            for part in p.parts:
                if "seed=" in part:
                    seed = int(part.split("seed=")[-1].split("__")[0])
            val_col = next(
                (c for c in ("actual_reward_selected", "policy_rewards_greedy") if c in df.columns),
                None,
            )
            oracle_cols = [c for c in df.columns if "value_greedy" in c or c.endswith("_greedy")]
            nll_col = next((c for c in ("val_nll", "best_val_nll") if c in df.columns), None)
            if val_col is None:
                continue
            by_nll = _pick(df, nll_col, maximize=False) if nll_col else None
            # oracle ceiling: max of logged oracle greedy among trial rows if present
            ceil = np.nan
            if oracle_cols:
                # take max across oracle cols per row then max over trials
                ceil = float(df[oracle_cols].max(axis=1).max())
            v_sel = float(by_nll[val_col]) if by_nll is not None else float(df[val_col].iloc[0])
            rows.append(
                dict(
                    tag=tag,
                    gamma=g,
                    seed=seed,
                    path=str(p),
                    V_selected=v_sel,
                    V_oracle_ceil=ceil,
                    gap_pt=100.0 * (ceil - v_sel) if np.isfinite(ceil) else np.nan,
                    oracle_cols=oracle_cols[:5],
                    n_trials=len(df),
                )
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # probe schema from one blob trials file
    sample = list(ROOT.glob("run_nlres_p2_rstar_g*/**/blob*_trials.csv"))
    print(f"found {len(sample)} blob trials files")
    if sample:
        print("sample cols:", list(pd.read_csv(sample[0]).columns)[:40])
        print("sample path:", sample[0])

    blob = blob_selection_swap()
    cause = cause_oracle_ceiling()
    blob.to_csv(OUT / "blob_selection_swap.csv", index=False)
    cause.to_csv(OUT / "cause_oracle_ceiling.csv", index=False)

    summary = {"blob_n": int(len(blob)), "cause_n": int(len(cause))}
    if len(blob) and "delta_pt" in blob.columns and blob["delta_pt"].notna().any():
        sub = blob.dropna(subset=["delta_pt"])
        summary["blob_delta_mean_pt"] = float(sub["delta_pt"].mean())
        summary["blob_delta_by_gamma"] = (
            sub.groupby("gamma")["delta_pt"].agg(["mean", "std", "count"]).reset_index().to_dict(orient="records")
        )
        print("BLOB selection-swap ΔV (DR−NLL select) pt:")
        print(sub.groupby("gamma")["delta_pt"].agg(["mean", "std", "count"]).to_string())
    else:
        print("BLOB swap incomplete — check cols")
        if len(blob):
            print(blob.head().to_string())

    if len(cause) and cause["gap_pt"].notna().any():
        print("CausE oracle selection gap pt:")
        print(cause.groupby("gamma")["gap_pt"].agg(["mean", "std", "count"]).to_string())
    else:
        print("CausE ceiling incomplete")
        if len(cause):
            print(cause.head().to_string())

    (OUT / "tier0_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
