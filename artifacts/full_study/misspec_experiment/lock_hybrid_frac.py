"""Pilot f* for H-seq from SoftAND pilot tags (γ=0 and γ=100).

Lexicographic (PROTOCOL_DRAFT_hybrid.md S9):
  1. Pass G_well on γ=0: mean(V(H)-V(NLL)) >= -0.5 pt
  2. Among passers, maximize mean(V(H)-V(NLL)) on γ=100
  3. Break ties with smallest f
Prints FSTAR=<frac> for the shell launcher.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_tag(root: Path, tag: str) -> pd.DataFrame:
    run = root / f"run_{tag}"
    rows = []
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        df = pd.read_csv(sm)
        seed = int(str(sm.parent.name).split("seed=")[1].split("__")[0])
        # gamma from tag ..._g0 / _g100
        gamma = float(tag.rsplit("_g", 1)[-1])
        for method, g in df.groupby("method", sort=False):
            r = g.iloc[-1]
            if int(r.get("train_size", 0) or 0) <= 0:
                continue
            rows.append(dict(
                tag=tag, method=str(method), seed=seed, gamma=gamma,
                greedy=float(r["policy_rewards_greedy"]),
            ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/full_study")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", default="artifacts/full_study/misspec_experiment/hybrid_seq_lock.json")
    ap.add_argument("--hybrids", nargs="+",
                    default=["hybrid_seq_f0.25", "hybrid_seq_f0.5", "hybrid_seq_f0.75"])
    args = ap.parse_args()
    root = Path(args.root)
    df = pd.concat([_load_tag(root, t) for t in args.tags], ignore_index=True)
    if df.empty:
        raise SystemExit("no rows loaded from pilot tags")

    fracs = []
    for h in args.hybrids:
        f = float(h.split("_f", 1)[1])
        fracs.append((h, f))

    cands = []
    for h, f in fracs:
        row = {"method": h, "f": f}
        for gamma, key in [(0.0, "well"), (100.0, "misspec")]:
            sub = df[(df.gamma == gamma)]
            piv = sub.pivot_table(index="seed", columns="method", values="greedy")
            if h not in piv.columns or "nll" not in piv.columns:
                row[f"delta_nll_{key}"] = float("nan")
                row[f"n_{key}"] = 0
                continue
            d = 100.0 * (piv[h] - piv["nll"])
            row[f"delta_nll_{key}"] = float(d.mean())
            row[f"n_{key}"] = int(d.notna().sum())
            if "opc" in piv.columns:
                row[f"delta_opc_{key}"] = float((100.0 * (piv[h] - piv["opc"])).mean())
            if "nll_dr" in piv.columns:
                row[f"delta_nlldr_{key}"] = float((100.0 * (piv[h] - piv["nll_dr"])).mean())
        row["g_well"] = bool(row.get("delta_nll_well", -999) >= -0.5)
        cands.append(row)

    cands_df = pd.DataFrame(cands)
    passers = cands_df[cands_df.g_well].copy()
    if passers.empty:
        # fallback: least-bad well-spec among all
        pick = cands_df.sort_values(["delta_nll_well", "f"], ascending=[False, True]).iloc[0]
        abort = True
    else:
        pick = passers.sort_values(["delta_nll_misspec", "f"], ascending=[False, True]).iloc[0]
        abort = False

    out = {
        "f_star": float(pick["f"]),
        "method": str(pick["method"]),
        "abort_g_well": bool(abort),
        "candidates": cands,
        "pick": pick.to_dict(),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
    # shell-readable
    print(f"FSTAR={pick['f']:g}")


if __name__ == "__main__":
    main()
