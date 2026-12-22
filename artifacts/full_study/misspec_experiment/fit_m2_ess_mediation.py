#!/usr/bin/env python3
"""Fit M2 — ESS mediation: D ~ logN + ρ + logN×ρ on SoftAND/ST ladders.

Reads ess_everywhere_long.csv; writes m2_ess_mediation.md (+ prints coeffs).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
LONG = OUT / "ess_everywhere_long.csv"

# Primary SoftAND / SoftThresh identifying + confirmatory + infinity tags
FOCUS_PREFIXES = (
    "scale_sm_softand_g",
    "scale_p5_softand_g",
    "scale_p2_st15_g",
    "scale_p2b800_st15_g",
    "scale_p2b1600_st15_g",
    "scale_inf_softand_g",
    "scale_inf_st15_g",
)


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return beta, se, r2 for y = X beta (X includes intercept col)."""
    n, p = X.shape
    xtx = X.T @ X
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    df = max(n - p, 1)
    sigma2 = float(resid @ resid) / df
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    return beta, se, r2


def fit_block(df: pd.DataFrame, label: str) -> dict:
    d = df.dropna(subset=["D", "train_size", "rho_opc"]).copy()
    if len(d) < 20:
        return {"label": label, "n": len(d), "ok": False}
    logN = np.log(d["train_size"].to_numpy(dtype=float))
    rho = d["rho_opc"].to_numpy(dtype=float)
    # ρ often ~0.005 — scale to percent for readable β
    rho_pct = rho * 100.0
    y = d["D"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(d)), logN, rho_pct, logN * rho_pct])
    beta, se, r2 = _ols(y, X)
    names = ["alpha", "beta_logN", "beta_rho_pct", "beta_logN_x_rho"]
    # t-approx with large df → 1.96
    out = {"label": label, "n": len(d), "ok": True, "r2": r2}
    for name, b, s in zip(names, beta, se):
        t = b / s if s > 0 else float("nan")
        out[name] = float(b)
        out[f"se_{name}"] = float(s)
        out[f"t_{name}"] = float(t)
        out[f"sig_{name}"] = abs(t) > 1.96 if t == t else False
    # also correlation of ρ with sign(D)
    out["corr_rho_D"] = float(np.corrcoef(rho, y)[0, 1]) if len(d) > 2 else float("nan")
    out["mean_rho"] = float(rho.mean())
    out["frac_opc_clear"] = float((y > 0).mean())  # rough; not CI-clear
    return out


def main() -> None:
    df = pd.read_csv(LONG)
    # focus SoftAND/ST primary ladders
    mask = df["tag"].astype(str).apply(lambda t: any(t.startswith(p) for p in FOCUS_PREFIXES))
    focus = df[mask].copy()

    blocks = []
    blocks.append(fit_block(focus, "all SoftAND/ST focus tags"))
    for fam, pred in [
        ("SoftAND (sm+p5+inf)", lambda t: "softand" in t),
        ("SoftThresh (p2+p2b+inf)", lambda t: "st15" in t or "softthresh" in t),
    ]:
        blocks.append(fit_block(focus[focus["tag"].map(pred)], fam))
    # per-γ SoftAND identifying only
    for g in ("0", "0.5", "2"):
        sub = focus[focus["tag"].isin([f"scale_sm_softand_g{g}", f"scale_p5_softand_g{g}", f"scale_inf_softand_g{g}"])]
        blocks.append(fit_block(sub, f"SoftAND γ={g} (sm/p5/inf)"))

    lines = [
        "# M2 — ESS mediation",
        "",
        "Model (seed-level):  $D = \\alpha + \\beta_N \\log N + \\beta_\\rho \\rho_{\\%} + \\beta_{N\\rho}(\\log N)\\rho_{\\%} + \\varepsilon$",
        "where $\\rho_{\\%}=100\\cdot\\mathrm{ESS}_{\\mathrm{OPC}}/N$.",
        "",
        f"Source: `{LONG.name}` focus tags: SoftAND sm/p5/inf + SoftThresh p2/p2b/inf.",
        "",
        "| block | n | α | β_logN | β_ρ% | β_logN×ρ | R² | corr(ρ,D) | mean ρ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in blocks:
        if not b.get("ok"):
            lines.append(f"| {b['label']} | {b['n']} | — | — | — | — | — | — | — |")
            continue

        def cell(name: str) -> str:
            v = b[name]
            sig = "*" if b.get(f"sig_{name}") else ""
            return f"{v:+.3f}{sig}"

        lines.append(
            f"| {b['label']} | {b['n']} | {cell('alpha')} | {cell('beta_logN')} | "
            f"{cell('beta_rho_pct')} | {cell('beta_logN_x_rho')} | {b['r2']:.3f} | "
            f"{b['corr_rho_D']:+.3f} | {b['mean_rho']*100:.2f}% |"
        )
    lines += [
        "",
        "\\* = |t|>1.96. **Prediction from protocol:** β_ρ weak / wrong-signed for explaining OPC wins;",
        "ρ alone should not flip the winner vs D-CI rule.",
        "",
    ]
    # kill check: does higher ρ predict OPC (D>0)?
    d = focus.dropna(subset=["D", "rho_opc"])
    if len(d) >= 20:
        # tertiles of ρ
        q = d["rho_opc"].quantile([0.33, 0.66]).to_list()
        d = d.copy()
        d["rho_bin"] = pd.cut(d["rho_opc"], [-np.inf, q[0], q[1], np.inf], labels=["lowρ", "midρ", "highρ"])
        lines.append("## ρ tertiles vs mean D")
        lines.append("")
        lines.append("| ρ bin | n | mean D | mean ρ | frac D>0 |")
        lines.append("|---|---:|---:|---:|---:|")
        for lab, g in d.groupby("rho_bin", observed=True):
            lines.append(
                f"| {lab} | {len(g)} | {g['D'].mean():+.3f} | {g['rho_opc'].mean()*100:.2f}% | {(g['D']>0).mean()*100:.0f}% |"
            )
        lines.append("")
        # disagreement rate: ρ-median rule vs sign(D)
        med = d["rho_opc"].median()
        # "ρ rule": high ρ → prefer OPC — check if that matches sign(D)
        pred_opc = d["rho_opc"] >= med
        true_opc = d["D"] > 0
        disagree = float((pred_opc != true_opc).mean())
        lines.append(
            f"**Kill check:** median-ρ→OPC rule disagrees with sign(D) on **{disagree*100:.1f}%** of cells "
            f"(protocol kill if >20%)."
        )
        lines.append("")

    out = OUT / "m2_ess_mediation.md"
    out.write_text("\n".join(lines))
    print(out.read_text())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
