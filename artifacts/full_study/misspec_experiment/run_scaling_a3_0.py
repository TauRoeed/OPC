#!/usr/bin/env python3
"""Scaling laws P0-A3-0 — cheap oracle / NLL diagnostics before any huge-N floor run.

Settles whether V_lin_lik is under-optimized vs a genuinely non-monotone value path.
See SCALING_LAWS_RUN_PLAN.md (A3-0). GPU minutes, not hours.

Outputs under artifacts/full_study/misspec_experiment/phase0_a3_0/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path("artifacts/full_study/misspec_experiment/phase0_a3_0")
EMB = Path("BPR/embeddings")
RSTAR_SPEC = "s=1,m=4,psi=tanh"


def _build_world(seed: int, *, bias: str, gamma: float, kind: str):
    """Match ``measure_recoverability.py`` world construction bit-for-bit."""
    from utils.representation_bias import WorldConfig, build_world

    ux = np.load(EMB / "ml_user_factors.npy")
    ia = np.load(EMB / "ml_item_factors.npy")
    ib = np.load(EMB / "ml_item_bias.npy")
    rk = "none" if float(gamma) <= 0 else str(kind)
    return build_world(
        ux,
        ia,
        bias,
        seed=int(seed),
        config=WorldConfig(),  # same defaults as recoverability
        item_bias=ib,
        residual_gamma=float(gamma),
        residual_kind=rk,
        residual_spec=RSTAR_SPEC,
    )


def _oracle_row(dataset, *, steps: int, fit_users: int, seed: int, tag: str, device: str):
    from training.class_oracles import class_oracles

    rows = class_oracles(
        dataset,
        classes=("affine_bilinear",),
        objectives=("likelihood", "value"),
        steps=int(steps),
        fit_users=int(fit_users),
        seed=int(seed),
        device=device,
    )
    out = {"tag": tag, "steps": steps, "fit_users": fit_users, "seed": int(seed)}
    for r in rows:
        key = f"{r['class']}_{r['objective']}"
        out[f"{key}_greedy"] = float(r["greedy"])
        out[f"{key}_fit_obj"] = float(r["fit_objective"])
        out[f"{key}_flat"] = bool(r["flat"])
        out[f"{key}_trace_last"] = float(r["trace_last"])
        out[f"{key}_lr"] = float(r["lr"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=300)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = args.device
    seed = int(args.seed)

    rows = []
    # 1) Stock recoverability budget vs 10× steps / all-users on γ=0 high-bias
    print(f"[A3-0] world γ=0 high-bias seed={seed}", flush=True)
    w0 = _build_world(seed, bias="high", gamma=0.0, kind="none")
    n_users = int(w0["n_users"])
    for tag, steps, fit_users in [
        ("stock_recov", 2000, 15000),
        ("class_default", 3000, 20000),
        ("10x_steps", 20000, 15000),
        ("all_users_10x", 20000, n_users),
    ]:
        print(f"  oracle {tag} steps={steps} fit_users={fit_users}", flush=True)
        rows.append(
            {
                **_oracle_row(w0, steps=steps, fit_users=fit_users, seed=seed, tag=tag, device=device),
                "bias": "high",
                "gamma": 0.0,
                "kind": "none",
            }
        )

    # 2) Well-spec checks: bias=none and warp-only (high/none/none style = bias high but residual none already)
    #    Protocol: bias=none must have V_lin_val ≈ V_lin_lik; warp-only candidate for Phase-1 control.
    print(f"[A3-0] world bias=none γ=0 seed={seed}", flush=True)
    wn = _build_world(seed, bias="none", gamma=0.0, kind="none")
    rows.append(
        {
            **_oracle_row(wn, steps=3000, fit_users=min(20000, int(wn["n_users"])), seed=seed, tag="bias_none", device=device),
            "bias": "none",
            "gamma": 0.0,
            "kind": "none",
        }
    )

    df = pd.DataFrame(rows)
    out_csv = OUT / f"a3_0_oracles_seed{seed}.csv"
    df.to_json(OUT / f"a3_0_oracles_seed{seed}.json", orient="records", indent=2)
    df.to_csv(out_csv, index=False)

    # Decision summary
    stock = df[df["tag"] == "stock_recov"].iloc[0]
    big = df[df["tag"] == "all_users_10x"].iloc[0]
    lik_stock = float(stock["affine_bilinear_likelihood_greedy"])
    lik_big = float(big["affine_bilinear_likelihood_greedy"])
    flat_big = bool(big["affine_bilinear_likelihood_flat"])
    none_row = df[df["tag"] == "bias_none"].iloc[0]
    none_gap = abs(
        float(none_row["affine_bilinear_value_greedy"]) - float(none_row["affine_bilinear_likelihood_greedy"])
    )

    # calc_greedy_reward returns click-rate fractions; gates are in percentage points.
    delta_pt = 100.0 * (lik_big - lik_stock)
    none_gap_pt = 100.0 * none_gap
    decision = {
        "seed": seed,
        "units": "greedy CTR fraction; *_pt = percentage points",
        "V_lin_lik_stock_recov": lik_stock,
        "V_lin_lik_stock_recov_pt": 100.0 * lik_stock,
        "V_lin_lik_all_users_10x": lik_big,
        "V_lin_lik_all_users_10x_pt": 100.0 * lik_big,
        "delta_greedy_10x_minus_stock_pt": delta_pt,
        "flat_all_users_10x": flat_big,
        "bias_none_val_minus_lik_abs_pt": none_gap_pt,
        "oracle_underoptimized_suspect": bool(delta_pt > 0.5),
        "bias_none_wellspec_ok": bool(none_gap_pt <= 0.5),
        "next": (
            "If oracle_underoptimized_suspect: recompute V_lin_lik for all scaling seeds; huge-N A3 not needed for pin. "
            "If not and learned CE still > oracle CE after production nll@100k: run A3 huge-N for non-monotone path. "
            "Do not use largest-N mean as floor. Compare stock_recov to recoverability pin for world parity."
        ),
    }
    (OUT / f"a3_0_decision_seed{seed}.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)
    print(f"wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
