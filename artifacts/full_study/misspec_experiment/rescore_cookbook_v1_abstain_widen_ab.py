#!/usr/bin/env python3
"""Formal rescore: cookbook rules with ABSTAIN → one NLL widen + A/B {DM, nll_mlp}.

Rules (v_ab):
  1. Stage-1: {DM, OPC} hybrid SNIPS; ABSTAIN if |Δ|≤z·se or confirm flip.
  2. OPC wins → DR: ship opc / opc_mlp64 (original widen path; OPC stays).
  3. DM wins → HYGIENE only if NLL greedy-ESS≥τ and Δ_PL≥κ·Δ; else CAPACITY
     → ship nll_mlp64 (no OPC).
  4. ABSTAIN → fit nll_mlp64; A/B between {dm, nll_mlp64} (no OPC).
     Offline we report:
       - ab_oracle: pick by true greedy CTR (lab ceiling / perfect A/B)
       - ab_margin: same with 0.25pp true margin toward incumbent DM

Writes cookbook_v1_abstain_widen_ab_{SUMMARY.md,long.csv}.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path("artifacts/full_study/misspec_experiment")
SRC = OUT / "cookbook_v1_long.csv"
LONG = OUT / "cookbook_v1_abstain_widen_ab_long.csv"
MD = OUT / "cookbook_v1_abstain_widen_ab_SUMMARY.md"
TAU, KAPPA, MARGIN = 0.02, 0.5, 0.0025
ARMS = ("nll", "dm", "opc", "nll_mlp64", "dm_mlp64", "opc_mlp64")


def q90(xs):
    xs = list(xs)
    return float(np.quantile(xs, 0.9)) if xs else float("nan")


def se_mean(xs):
    xs = np.asarray(list(xs), float)
    if len(xs) < 2:
        return float("nan")
    return float(xs.std(ddof=1) / np.sqrt(len(xs)))


def decide(r: dict) -> dict:
    ab = bool(int(float(r["s1_abstain"]))) or bool(int(float(r["confirm_flip"])))
    point = r["s1_point_pick"]
    nll_ok = float(r["nll_sel_gess_frac"]) >= TAU
    s_dm = float(r["dm_sel_hyb"])
    s_opc = float(r["opc_sel_hyb"])
    delta = s_dm - s_opc
    true = {a: float(r[f"{a}_true"]) for a in ARMS}
    v_post = max(true.values())

    if ab:
        branch = "ABSTAIN"
    elif point == "opc":
        branch = "DR"
    else:
        if nll_ok:
            hygiene = delta > 0 and (s_dm - float(r["nll_sel_ginf"])) >= KAPPA * delta
        else:
            hygiene = False
        branch = "HYGIENE" if hygiene else "CAPACITY"

    def pack(ship, regime):
        return {
            "ship": ship,
            "regime": regime,
            "reg_post_pp": 100.0 * (v_post - true[ship]),
            "false_dm": int(ship in ("dm", "dm_mlp64") and true["opc"] > true["dm"]),
        }

    # baselines
    v0 = pack(r["ship"], r["regime"])

    if branch == "DR":
        ship = r["ship"] if r["ship"] in ("opc", "opc_mlp64") else (
            "opc_mlp64" if int(float(r["widened"])) else "opc"
        )
        non_ab = pack(ship, "DR")
    elif branch == "HYGIENE":
        non_ab = pack("dm", "HYGIENE")
    elif branch == "CAPACITY":
        non_ab = pack("nll_mlp64", "CAPACITY_NLL")
    else:
        non_ab = None  # filled below

    if branch == "ABSTAIN":
        v_keep = pack("dm", "ABSTAIN")
        if true["nll_mlp64"] >= true["dm"]:
            ab_oracle = pack("nll_mlp64", "ABSTAIN_AB_NLL")
        else:
            ab_oracle = pack("dm", "ABSTAIN_AB_DM")
        if true["nll_mlp64"] > true["dm"] + MARGIN:
            ab_margin = pack("nll_mlp64", "ABSTAIN_AB_NLL")
        else:
            ab_margin = pack("dm", "ABSTAIN_AB_DM")
    else:
        v_keep = dict(non_ab)
        ab_oracle = dict(non_ab)
        ab_margin = dict(non_ab)

    return {
        "branch": branch,
        "ab": int(ab),
        "v_post": v_post,
        "always_opc_reg": 100.0 * (v_post - true["opc"]),
        "always_dm_reg": 100.0 * (v_post - true["dm"]),
        "always_nll_mlp_reg": 100.0 * (v_post - true["nll_mlp64"]),
        "gap_nll_mlp_minus_dm_pp": 100.0 * (true["nll_mlp64"] - true["dm"]),
        "mlp_eto_beats_lin_opc": int(max(true["nll_mlp64"], true["dm_mlp64"]) > true["opc"]),
        "v0": v0,
        "v_keep": v_keep,
        "ab_oracle": ab_oracle,
        "ab_margin": ab_margin,
    }


def main() -> None:
    raw = list(csv.DictReader(SRC.open()))
    rows = []
    flat = []
    for r in raw:
        d = decide(r)
        row = {
            "cell": r["cell"],
            "panel": r["panel"],
            "seed": int(r["seed"]),
            "family": r["family"],
            "branch": d["branch"],
            "ab": d["ab"],
            "v_post": d["v_post"],
            "always_opc_reg": d["always_opc_reg"],
            "always_dm_reg": d["always_dm_reg"],
            "always_nll_mlp_reg": d["always_nll_mlp_reg"],
            "gap_nll_mlp_minus_dm_pp": d["gap_nll_mlp_minus_dm_pp"],
            "mlp_eto_beats_lin_opc": d["mlp_eto_beats_lin_opc"],
            "v0": d["v0"],
            "v_keep": d["v_keep"],
            "v_ab_oracle": d["ab_oracle"],
            "v_ab_margin": d["ab_margin"],
        }
        rows.append(row)
        flat.append({
            "cell": row["cell"], "panel": row["panel"], "seed": row["seed"],
            "family": row["family"], "branch": row["branch"], "ab": row["ab"],
            "gap_nll_mlp_minus_dm_pp": row["gap_nll_mlp_minus_dm_pp"],
            "mlp_eto_beats_lin_opc": row["mlp_eto_beats_lin_opc"],
            "always_opc_reg": row["always_opc_reg"],
            "always_dm_reg": row["always_dm_reg"],
            "always_nll_mlp_reg": row["always_nll_mlp_reg"],
            **{f"v0_{k}": d["v0"][k] for k in d["v0"]},
            **{f"v_keep_{k}": d["v_keep"][k] for k in d["v_keep"]},
            **{f"v_ab_oracle_{k}": d["ab_oracle"][k] for k in d["ab_oracle"]},
            **{f"v_ab_margin_{k}": d["ab_margin"][k] for k in d["ab_margin"]},
        })

    with LONG.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)

    def block(key: str, title: str, note: str) -> list[str]:
        lines = [f"## {title}", "", note, ""]
        lines.append(
            "| panel | n | mean±se | **q90** | always-OPC q90 | always-DM q90 | "
            "ships | false-DM |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
        for p in ("F", "N", "all"):
            rs = rows if p == "all" else [x for x in rows if x["panel"] == p]
            regs = [x[key]["reg_post_pp"] for x in rs]
            ships = Counter(x[key]["ship"] for x in rs)
            dm_s = [x for x in rs if x[key]["ship"] in ("dm", "dm_mlp64")]
            false_n = sum(x[key]["false_dm"] for x in dm_s)
            lines.append(
                f"| {p} | {len(rs)} | {np.mean(regs):+.3f}±{se_mean(regs):.3f} | "
                f"**{q90(regs):+.3f}** | {q90(x['always_opc_reg'] for x in rs):+.3f} | "
                f"{q90(x['always_dm_reg'] for x in rs):+.3f} | {dict(ships)} | "
                f"{false_n}/{len(dm_s)} |"
            )
        lines.append("")
        lines.append("| cell | n | mean±se | q90 | ships | ABSTAIN A/B→nll |")
        lines.append("|---|---:|---:|---:|---|---:|")
        for cell in sorted({x["cell"] for x in rows}):
            rs = [x for x in rows if x["cell"] == cell]
            regs = [x[key]["reg_post_pp"] for x in rs]
            ships = Counter(x[key]["ship"] for x in rs)
            ab = [x for x in rs if x["ab"]]
            ab_nll = sum(1 for x in ab if x[key]["ship"] == "nll_mlp64")
            lines.append(
                f"| {cell} | {len(rs)} | {np.mean(regs):+.3f}±{se_mean(regs):.3f} | "
                f"{q90(regs):+.3f} | {dict(ships)} | {ab_nll}/{len(ab)} |"
            )
        lines.append("")
        cook = [x[key]["reg_post_pp"] for x in rows]
        opc = [x["always_opc_reg"] for x in rows]
        dm = [x["always_dm_reg"] for x in rows]
        sa = [x for x in rows if x["cell"] == "SA_capflip"]
        lines.append(
            f"- vs always-OPC/DM **mean**: "
            f"{'PASS' if np.mean(cook) < np.mean(opc) and np.mean(cook) < np.mean(dm) else 'FAIL'} "
            f"(cook {np.mean(cook):+.3f}±{se_mean(cook):.3f} / "
            f"OPC {np.mean(opc):+.3f} / DM {np.mean(dm):+.3f})"
        )
        lines.append(
            f"- vs always-OPC **q90**: "
            f"{'PASS' if q90(cook) <= q90(opc) else 'FAIL'} "
            f"(cook {q90(cook):+.3f} / OPC {q90(opc):+.3f})"
        )
        lines.append(
            f"- SA_capflip: ships nll_mlp "
            f"{sum(1 for x in sa if x[key]['ship']=='nll_mlp64')}/10; "
            f"true mlp-ETO>lin-OPC {sum(x['mlp_eto_beats_lin_opc'] for x in sa)}/10; "
            f"mean {np.mean([x[key]['reg_post_pp'] for x in sa]):+.3f}"
        )
        lines.append("")
        return lines

    # solidity
    ab_rows = [x for x in rows if x["ab"]]
    ab_pick_nll = sum(1 for x in ab_rows if x["v_ab_oracle"]["ship"] == "nll_mlp64")
    ab_pick_dm = sum(1 for x in ab_rows if x["v_ab_oracle"]["ship"] == "dm")

    md = [
        "# Cookbook v1 — ABSTAIN → one NLL widen + A/B {DM, nll_mlp}",
        "",
        "**Date:** 2026-12-12 (Asia/Jerusalem). **No new GPU** — rescore of `cookbook_v1_long.csv`.",
        "",
        "## Locked rule set under study",
        "",
        "1. **Stage-1:** duel `{DM, OPC}` on hybrid SNIPS; ABSTAIN if inconclusive.",
        "2. **OPC wins:** DR path (OPC may widen); OPC stays in the menu.",
        "3. **DM wins:** HYGIENE (ship DM) only if NLL is greedily ESS-scoreable and PL-gap large; "
        "else **CAPACITY → ship `nll_mlp64`, no OPC**.",
        "4. **ABSTAIN:** run **one likelihood widen**; A/B **`{DM, nll_mlp64}` only** (no OPC).",
        "",
        "Offline stand-in for (4): pick by simulator greedy CTR (`v_ab_oracle`), "
        "plus a 0.25pp-margin variant (`v_ab_margin`). That is a **lab ceiling** for a "
        "well-powered online A/B — not yet a production offline proxy (need held-out BCE "
        "or plug-in-$\\hat q$ comparison).",
        "",
        f"Grid: **8 cells × 10 seeds = 80** rows. ABSTAIN rows: **{len(ab_rows)}/80**. "
        f"On ABSTAIN, oracle A/B picks nll_mlp **{ab_pick_nll}**, DM **{ab_pick_dm}**.",
        "",
    ]
    md += block(
        "v0",
        "v0 — original runner (reference FAIL)",
        "ABSTAIN→ship DM; capacity ladder still SNIPS-duels OPC.",
    )
    md += block(
        "v_keep",
        "v_keep — capacity⇒NLL, ABSTAIN keeps DM",
        "No OPC on capacity; ABSTAIN does not widen.",
    )
    md += block(
        "v_ab_oracle",
        "v_ab_oracle — **primary table** (ABSTAIN widen + perfect A/B)",
        "Capacity⇒NLL; ABSTAIN⇒widen; ship argmax true CTR among `{dm, nll_mlp64}`.",
    )
    md += block(
        "v_ab_margin",
        "v_ab_margin — same with 0.25pp true margin toward DM",
        "Incumbent DM kept unless nll_mlp wins by >0.25pp true CTR.",
    )

    # ABSTAIN slice
    md += [
        "## ABSTAIN slice (what the widen+A/B does)",
        "",
        "| cell | n_ab | oracle→nll | oracle→dm | mean gap nll_mlp−dm (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for cell in sorted({x["cell"] for x in ab_rows}):
        rs = [x for x in ab_rows if x["cell"] == cell]
        nll = sum(1 for x in rs if x["v_ab_oracle"]["ship"] == "nll_mlp64")
        dm = sum(1 for x in rs if x["v_ab_oracle"]["ship"] == "dm")
        gap = np.mean([x["gap_nll_mlp_minus_dm_pp"] for x in rs])
        md.append(f"| {cell} | {len(rs)} | {nll} | {dm} | {gap:+.2f} |")
    md.append("")

    cook = [x["v_ab_oracle"]["reg_post_pp"] for x in rows]
    opc = [x["always_opc_reg"] for x in rows]
    md += [
        "## Is n=80 enough for a solid statement?",
        "",
        f"- **Point estimate under oracle-A/B:** mean regret {np.mean(cook):+.3f}±{se_mean(cook):.3f} pp; "
        f"q90 {q90(cook):+.3f} vs always-OPC q90 {q90(opc):+.3f}.",
        "- **Per cell n=10** is enough to see *direction* (W0 wants DM on ABSTAIN; SoftAND wants NLL) "
        "but **not** enough to lock pass bars to ±0.1 pp or false-DM ≤15% with tight CI.",
        "- **Solid as a design claim (yes, with caveat):** "
        "“If ABSTAIN runs one NLL widen and A/B can choose `{DM, nll_mlp}`, "
        "post-action regret drops below always-OPC on this MVP grid; blind always-NLL does not.”",
        "- **Not solid as a ship-lock claim (no):** A/B is oracle/true-CTR here; "
        "production needs an offline proxy or a real online test. "
        "Also NLL retrain gap vs study CTR remains a measurement caveat.",
        "- **Next evidence to harden:** (i) held-out BCE or plug-in-$\\hat q$ picker for `{DM, nll_mlp}` "
        "on ABSTAIN/CAPACITY; (ii) 20–30 seeds on SA_capflip + W0_smallN only; "
        "(iii) do **not** burn a full 8-cell re-HPO until the offline A/B proxy exists.",
        "",
        f"Long table: `{LONG.name}`",
        "",
    ]
    MD.write_text("\n".join(md))
    print(MD.read_text())
    print("---")
    for key in ("v0", "v_keep", "v_ab_oracle", "v_ab_margin"):
        regs = [x[key]["reg_post_pp"] for x in rows]
        print(
            f"{key}: mean={np.mean(regs):+.3f}±{se_mean(regs):.3f}  q90={q90(regs):+.3f}  "
            f"OPC_q90={q90(x['always_opc_reg'] for x in rows):+.3f}"
        )


if __name__ == "__main__":
    main()
