#!/usr/bin/env python3
"""Recompute V_lin_lik with a stronger oracle budget (A3-0 follow-up).

Does not overwrite recoverability/oracles.csv; writes phase0_a3_0/lik_oracles_strong.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from training.class_oracles import class_oracles
from utils.representation_bias import WorldConfig, build_world

OUT = Path("artifacts/full_study/misspec_experiment/phase0_a3_0")
EMB = Path("BPR/embeddings")
RSTAR = "s=1,m=4,psi=tanh"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[300, 301, 302])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.5, 2.0])
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    X = np.load(EMB / "ml_user_factors.npy")
    A = np.load(EMB / "ml_item_factors.npy")
    ib = np.load(EMB / "ml_item_bias.npy")
    rows = []
    for seed in args.seeds:
        for g in args.gammas:
            rk = "none" if float(g) <= 0 else "rstar"
            print(f"seed={seed} γ={g} steps={args.steps} fit_users=all", flush=True)
            w = build_world(
                X, A, "high", seed=int(seed), config=WorldConfig(), item_bias=ib,
                residual_gamma=float(g), residual_kind=rk, residual_spec=RSTAR,
            )
            n_u = int(w["n_users"])
            for tag, steps, fit_users in [
                ("stock_2k_15k", 2000, 15000),
                ("strong_20k_all", int(args.steps), n_u),
            ]:
                co = class_oracles(
                    w, classes=("affine_bilinear",), objectives=("likelihood", "value"),
                    steps=steps, fit_users=fit_users, seed=int(seed), device=args.device,
                )
                by = {(r["class"], r["objective"]): r for r in co}
                lik = by[("affine_bilinear", "likelihood")]
                val = by[("affine_bilinear", "value")]
                row = dict(
                    tag=tag, seed=int(seed), gamma=float(g), steps=steps, fit_users=fit_users,
                    V_lin_lik=float(lik["greedy"]), V_lin_value=float(val["greedy"]),
                    lik_fit_obj=float(lik["fit_objective"]), lik_flat=bool(lik["flat"]),
                    lik_lr=float(lik["lr"]),
                )
                rows.append(row)
                print(
                    f"  {tag}: lik={100*row['V_lin_lik']:.2f}pt val={100*row['V_lin_value']:.2f}pt flat={row['lik_flat']}",
                    flush=True,
                )
    out = OUT / "lik_oracles_strong.csv"
    with out.open("w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
