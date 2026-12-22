#!/usr/bin/env python3
"""Re-score cookbook_v1_long.csv under: capacity ⇒ ship NLL, drop OPC.

No GPU. Writes cookbook_v1_nocap_opc_{long.csv,SUMMARY.md}.

Stage-1 stays {DM, OPC} hybrid SNIPS.
DM win → HYGIENE only if NLL greedy-ESS ≥ τ; else CAPACITY → nll_mlp64 (no OPC).
OPC win → DR (keep OPC / opc_mlp64).
v3: ABSTAIN also widens to nll_mlp64.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("artifacts/full_study/misspec_experiment")
SRC = OUT / "cookbook_v1_long.csv"
LONG = OUT / "cookbook_v1_nocap_opc_long.csv"
MD = OUT / "cookbook_v1_nocap_opc_SUMMARY.md"
TAU = 0.02
KAPPA = 0.5
ARMS = ("nll", "dm", "opc", "nll_mlp64", "dm_mlp64", "opc_mlp64")


def q90(xs) -> float:
    xs = list(xs)
    return float(np.quantile(xs, 0.9)) if xs else float("nan")


def decide(r: dict) -> dict:
    s1_ab = bool(int(float(r["s1_abstain"]))) or bool(int(float(r["confirm_flip"])))
    point = r["s1_point_pick"]
    nll_gess = float(r["nll_sel_gess_frac"])
    s_dm = float(r["dm_sel_hyb"])
    s_opc = float(r["opc_sel_hyb"])
    s_nll_g = float(r["nll_sel_ginf"])
    delta = s_dm - s_opc
    nll_scorable = nll_gess >= TAU

    true = {a: float(r[f"{a}_true"]) for a in ARMS}
    v_post = max(true.values())

    def pack(ship: str, regime: str) -> dict:
        return {
            "ship": ship,
            "regime": regime,
            "v": true[ship],
            "reg_post_pp": 100.0 * (v_post - true[ship]),
            "false_dm_linopc": int(ship in ("dm", "dm_mlp64") and true["opc"] > true["dm"]),
        }

    # v0: original
    v0 = pack(r["ship"], r["regime"])

    # v2 primary redesign
    if s1_ab:
        v2 = pack("dm", "ABSTAIN")
    elif point == "opc":
        # DR branch — prefer original OPC-family ship, else opc_mlp64 if widened
        ship = r["ship"] if r["ship"] in ("opc", "opc_mlp64") else (
            "opc_mlp64" if int(float(r["widened"])) else "opc"
        )
        v2 = pack(ship, "DR")
    else:
        if nll_scorable:
            d_pl = s_dm - s_nll_g
            hygiene = delta > 0 and d_pl >= KAPPA * delta
        else:
            hygiene = False
        v2 = pack("dm", "HYGIENE") if hygiene else pack("nll_mlp64", "CAPACITY_NLL")

    # v3: abstain → nll_mlp64
    if s1_ab:
        v3 = pack("nll_mlp64", "ABSTAIN_CAPACITY_NLL")
    else:
        v3 = dict(v2)

    return {
        "nll_scorable": int(nll_scorable),
        "nll_sel_gess_frac": nll_gess,
        "v_post": v_post,
        "always_opc_reg": 100.0 * (v_post - true["opc"]),
        "always_dm_reg": 100.0 * (v_post - true["dm"]),
        "always_nll_mlp_reg": 100.0 * (v_post - true["nll_mlp64"]),
        "mlp_eto_beats_lin_opc": int(max(true["nll_mlp64"], true["dm_mlp64"]) > true["opc"]),
        "nll_mlp_is_oracle": int(abs(true["nll_mlp64"] - v_post) < 1e-12),
        "v0": v0,
        "v2": v2,
        "v3": v3,
    }


def summarize(out_rows: list[dict], key: str, title: str) -> list[str]:
    lines = [f"## {title}", ""]
    lines.append(
        "| panel | n | mean | **q90** | OPC q90 | DM q90 | nll_mlp q90 | "
        "regimes | false-DM | SA_capflip nll_mlp | SA true mlpETO>linOPC |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for p in ("F", "N", "all"):
        rs = out_rows if p == "all" else [r for r in out_rows if r["panel"] == p]
        n = len(rs)
        regs = [r[key]["reg_post_pp"] for r in rs]
        regimes = Counter(r[key]["regime"] for r in rs)
        dm_ships = [r for r in rs if r[key]["ship"] in ("dm", "dm_mlp64")]
        false_n = sum(r[key]["false_dm_linopc"] for r in dm_ships)
        sa = [r for r in rs if r["cell"] == "SA_capflip"]
        sa_nll = sum(1 for r in sa if r[key]["ship"] == "nll_mlp64")
        sa_bar = sum(r["mlp_eto_beats_lin_opc"] for r in sa)
        lines.append(
            f"| {p} | {n} | {np.mean(regs):+.3f} | **{q90(regs):+.3f}** | "
            f"{q90(r['always_opc_reg'] for r in rs):+.3f} | "
            f"{q90(r['always_dm_reg'] for r in rs):+.3f} | "
            f"{q90(r['always_nll_mlp_reg'] for r in rs):+.3f} | "
            f"{dict(regimes)} | {false_n}/{len(dm_ships)} | {sa_nll}/{len(sa)} | {sa_bar}/{len(sa)} |"
        )
    lines.append("")
    lines.append("| cell | ships | mean | q90 |")
    lines.append("|---|---|---:|---:|")
    for cell in sorted({r["cell"] for r in out_rows}):
        rs = [r for r in out_rows if r["cell"] == cell]
        ships = Counter(r[key]["ship"] for r in rs)
        vals = [r[key]["reg_post_pp"] for r in rs]
        lines.append(f"| {cell} | {dict(ships)} | {np.mean(vals):+.3f} | {q90(vals):+.3f} |")
    lines.append("")
    cook = [r[key]["reg_post_pp"] for r in out_rows]
    opc = [r["always_opc_reg"] for r in out_rows]
    dm = [r["always_dm_reg"] for r in out_rows]
    sa = [r for r in out_rows if r["cell"] == "SA_capflip"]
    lines.append(
        f"- Beat always-* on **mean**: "
        f"{'PASS' if np.mean(cook) < np.mean(opc) and np.mean(cook) < np.mean(dm) else 'FAIL'} "
        f"(cook {np.mean(cook):+.3f} / OPC {np.mean(opc):+.3f} / DM {np.mean(dm):+.3f})"
    )
    lines.append(
        f"- Beat always-OPC on **q90**: "
        f"{'PASS' if q90(cook) <= q90(opc) else 'FAIL'} "
        f"(cook {q90(cook):+.3f} / OPC {q90(opc):+.3f})"
    )
    lines.append(
        f"- SA_capflip ships nll_mlp64: "
        f"{sum(1 for r in sa if r[key]['ship']=='nll_mlp64')}/10 "
        f"(true mlp-ETO>lin-OPC {sum(r['mlp_eto_beats_lin_opc'] for r in sa)}/10)"
    )
    lines.append(
        f"- Rows where nll_mlp64 is post-oracle: "
        f"{sum(r['nll_mlp_is_oracle'] for r in out_rows)}/{len(out_rows)}"
    )
    lines.append("")
    return lines


def main() -> None:
    raw = list(csv.DictReader(SRC.open()))
    out_rows = []
    flat = []
    for r in raw:
        d = decide(r)
        row = {
            "cell": r["cell"],
            "panel": r["panel"],
            "seed": r["seed"],
            "family": r["family"],
            "bias": r["bias"],
            "gamma": r["gamma"],
            **{k: d[k] for k in (
                "nll_scorable", "nll_sel_gess_frac", "v_post",
                "always_opc_reg", "always_dm_reg", "always_nll_mlp_reg",
                "mlp_eto_beats_lin_opc", "nll_mlp_is_oracle",
            )},
            "v0": d["v0"],
            "v2": d["v2"],
            "v3": d["v3"],
        }
        out_rows.append(row)
        flat.append({
            **{k: row[k] for k in (
                "cell", "panel", "seed", "family", "bias", "gamma",
                "nll_scorable", "nll_sel_gess_frac", "v_post",
                "always_opc_reg", "always_dm_reg", "always_nll_mlp_reg",
                "mlp_eto_beats_lin_opc", "nll_mlp_is_oracle",
            )},
            **{f"v0_{k}": d["v0"][k] for k in d["v0"]},
            **{f"v2_{k}": d["v2"][k] for k in d["v2"]},
            **{f"v3_{k}": d["v3"][k] for k in d["v3"]},
        })

    with LONG.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)

    md = [
        "# Cookbook v1 — rescore: capacity ⇒ NLL, no OPC",
        "",
        "No new GPU. Source `cookbook_v1_long.csv`.",
        "",
        "**Redesign:** Stage-1 `{DM,OPC}` on hybrid SNIPS unchanged. "
        "DM-win → HYGIENE only if NLL greedy-ESS ≥ 0.02 (else cannot fairly SNIPS-score NLL). "
        "CAPACITY → ship **`nll_mlp64`**, never re-invite OPC. "
        "OPC-win → DR widen stays.",
        "",
    ]
    md += summarize(out_rows, "v0", "v0 — original runner")
    md += summarize(out_rows, "v2", "v2 — capacity⇒NLL, no OPC (primary)")
    md += summarize(out_rows, "v3", "v3 — v2 + ABSTAIN→nll_mlp64")
    md += [
        "## Takeaway",
        "",
        "Compare v2/v3 to v0 on q90 vs always-OPC and on SA_capflip NLL ships.",
        "Production PL-gap still wants held-out BCE (not in this CSV); ESS-gate is the offline proxy.",
        "",
        f"Long: `{LONG.name}`",
    ]
    MD.write_text("\n".join(md) + "\n")
    print(f"Wrote {LONG} ({len(flat)} rows)")
    print(f"Wrote {MD}")
    # quick stdout
    for key, name in (("v0", "v0"), ("v2", "v2"), ("v3", "v3")):
        regs = [r[key]["reg_post_pp"] for r in out_rows]
        opc = [r["always_opc_reg"] for r in out_rows]
        sa = sum(1 for r in out_rows if r["cell"] == "SA_capflip" and r[key]["ship"] == "nll_mlp64")
        print(
            f"{name}: mean {np.mean(regs):+.3f}  q90 {q90(regs):+.3f}  "
            f"OPC_q90 {q90(opc):+.3f}  SA_nll {sa}/10  "
            f"ships {Counter(r[key]['ship'] for r in out_rows)}"
        )


if __name__ == "__main__":
    main()
