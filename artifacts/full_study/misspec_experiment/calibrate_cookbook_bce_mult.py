#!/usr/bin/env python3
"""Held-out calibration of BCE mult on the n=120 MVP (freeze / validate seed split)."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np

OUT = Path("artifacts/full_study/misspec_experiment")
SRC = OUT / "cookbook_v1_bce_mvp_long.csv"
MD = OUT / "cookbook_v1_bce_mult_calibration_SUMMARY.md"


def H(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


def click_rate(r: dict) -> float:
    if r.get("select_click_rate") not in (None, ""):
        return float(r["select_click_rate"])
    # schema-1 harden fallbacks
    return {"W0_smallN": 0.23355, "W0_midN": 0.23355, "SA_capflip": 0.08675}.get(r["cell"], 0.1)


def bce_pick(r: dict, mult: float) -> str:
    if str(r.get("family", "")) == "none" and str(r.get("bias", "none")) == "none":
        return "dm"
    return "nll_mlp64" if float(r["nll_mlp64_sel_bce"]) < mult * H(click_rate(r)) else "dm"


def ship_for(r: dict, mult: float) -> str:
    if r["branch"] == "DR":
        return r["ship"] if r["ship"] in ("opc", "opc_mlp64") else "opc"
    if r["branch"] == "HYGIENE":
        return "dm"
    if r["branch"] == "CAPACITY":
        return "nll_mlp64"
    return bce_pick(r, mult)


def reg(r: dict, ship: str) -> float:
    return 100.0 * (float(r["v_post"]) - float(r[f"{ship}_true"]))


def q90(xs):
    xs = list(xs)
    return float(np.quantile(xs, 0.9)) if xs else float("nan")


def main() -> None:
    rows = list(csv.DictReader(SRC.open()))
    ab = [r for r in rows if r["branch"] == "ABSTAIN"]
    # Freeze on even seeds; validate on odd (held-out CRN)
    freeze = [r for r in rows if int(r["seed"]) % 2 == 0]
    valid = [r for r in rows if int(r["seed"]) % 2 == 1]
    ab_f = [r for r in freeze if r["branch"] == "ABSTAIN"]
    ab_v = [r for r in valid if r["branch"] == "ABSTAIN"]

    def agree(rs, mult):
        return sum(1 for r in rs if bce_pick(r, mult) == r["ab_oracle_pick"])

    def metrics(rs, mult):
        regs = [reg(r, ship_for(r, mult)) for r in rs]
        opc = [float(r["always_opc_reg"]) for r in rs]
        return dict(
            mean=float(np.mean(regs)),
            q90=q90(regs),
            opc_q90=q90(opc),
            pass_q90=q90(regs) <= q90(opc),
            pass_mean=float(np.mean(regs)) < float(np.mean(opc)),
        )

    # Sweep mult on freeze ABSTAIN agree; pick best then check valid
    sweep = [0.85, 0.90, 0.92, 0.95, 0.97, 1.00, 1.05]
    freeze_scores = []
    for m in sweep:
        freeze_scores.append((m, agree(ab_f, m), len(ab_f), metrics(freeze, m)))
    # primary: max ABSTAIN agree on freeze; tie-break by valid q90 later
    best_m = max(freeze_scores, key=lambda t: (t[1], -abs(t[0] - 0.95)))[0]

    lines = [
        "# BCE mult held-out calibration (MVP n=120)",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M')} (Asia/Jerusalem).",
        "Split: **freeze = even seeds**, **validate = odd seeds** (CRN held-out).",
        "Rule unchanged otherwise: well-spec ABSTAIN→DM; else BCE < mult·H(p).",
        "",
        f"Freeze ABSTAIN n={len(ab_f)}, validate ABSTAIN n={len(ab_v)}, "
        f"freeze rows={len(freeze)}, valid rows={len(valid)}.",
        "",
        "## Sweep on freeze",
        "",
        "| mult | freeze AB agree | freeze mean | freeze q90 | vs OPC q90 |",
        "|---:|---:|---:|---:|---|",
    ]
    for m, ag, n, met in freeze_scores:
        mark = " ← pick" if m == best_m else ""
        lines.append(
            f"| {m:.2f} | {ag}/{n} | {met['mean']:+.3f} | {met['q90']:+.3f} | "
            f"{'PASS' if met['pass_q90'] else 'FAIL'}{mark} |"
        )

    # locked candidate: best freeze; also report 0.95 if different
    candidates = sorted({best_m, 0.95})
    lines += ["", "## Validate (odd seeds)", "",
              "| mult | valid AB agree | valid mean | valid q90 | vs OPC |",
              "|---:|---:|---:|---:|---|"]
    for m in candidates:
        ag = agree(ab_v, m)
        met = metrics(valid, m)
        lines.append(
            f"| {m:.2f} | {ag}/{len(ab_v)} | {met['mean']:+.3f} | {met['q90']:+.3f} | "
            f"{'PASS' if met['pass_q90'] and met['pass_mean'] else 'FAIL'} |"
        )

    # full-grid at locked
    met_all = metrics(rows, best_m)
    ag_all = agree(ab, best_m)
    lines += [
        "",
        f"## Lock recommendation",
        "",
        f"- Freeze-picked mult = **{best_m:.2f}** "
        f"(freeze AB agree {agree(ab_f, best_m)}/{len(ab_f)}).",
        f"- Validate AB agree {agree(ab_v, best_m)}/{len(ab_v)}; "
        f"full-grid AB agree {ag_all}/{len(ab)}; "
        f"mean {met_all['mean']:+.3f}, q90 {met_all['q90']:+.3f} "
        f"vs OPC q90 {met_all['opc_q90']:+.3f}.",
        f"- Protocol default **0.95** "
        f"{'**confirmed**' if best_m == 0.95 else f'was close; prefer {best_m:.2f} or keep 0.95 if validate ties'}.",
        "",
    ]
    MD.write_text("\n".join(lines))
    print(MD.read_text())


if __name__ == "__main__":
    main()
