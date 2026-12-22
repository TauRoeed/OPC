#!/usr/bin/env python3
"""Stage-1 cookbook labels on existing ship/optimism CSVs: ABSTAIN + HYGIENE vs capacity.

No GPU. Joins snips_ship_rule_long + dm_opc_optimism_long.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

OUT = Path("artifacts/full_study/misspec_experiment")
MD = OUT / "cookbook_stage1_abstain_SUMMARY.md"
CSV = OUT / "cookbook_stage1_abstain_long.csv"
Z = 1.0  # ABSTAIN if |Δ| ≤ Z·se


def main() -> None:
    ship = {
        (r["cell_id"], r["seed"]): r
        for r in csv.DictReader((OUT / "snips_ship_rule_long.csv").open())
    }
    opt = list(csv.DictReader((OUT / "dm_opc_optimism_long.csv").open()))
    rows = []
    for r in opt:
        s = ship[(r["cell_id"], r["seed"])]
        for k in (
            "opc_true", "dm_true", "opc_soft", "dm_soft", "opc_ginf", "dm_ginf",
            "opc_gess", "dm_gess", "boot_delta_mean", "boot_delta_se",
            "reg2_hyb002", "point_hyb_delta",
        ):
            r[k] = float(r[k])
        nll_t = float(s["nll_true"])
        nll_sn = float(s["nll_snips"])
        dm_sn = float(s["dm_snips"])
        opc_sn = float(s["opc_snips"])
        delta_eto = dm_sn - nll_sn  # SNIPS hygiene
        gap_hyb = float(r["point_hyb_delta"])  # dm - opc hybrid scores
        se = max(float(r["boot_delta_se"]), 1e-12)
        abstain = abs(float(r["boot_delta_mean"])) <= Z * se
        oracle2 = r["oracle2"]
        hyb = r["pick_hyb002"]
        if abstain:
            regime = "ABSTAIN"
            ship_pick = "dm"  # safer default
        elif hyb == "opc":
            regime = "DR"
            ship_pick = "opc"
        else:
            # DM win: hygiene if Δ_ETO large and DM≻NLL on SNIPS
            if delta_eto >= 0.01:  # 1 pp SNIPS
                regime = "HYGIENE"
            else:
                regime = "CAPACITY"
            ship_pick = "dm"
        vstar3 = max(nll_t, r["opc_true"], r["dm_true"])
        rows.append(
            dict(
                cell_id=r["cell_id"],
                panel=r["panel"],
                seed=r["seed"],
                oracle2=oracle2,
                hyb_pick=hyb,
                ship_pick=ship_pick,
                regime=regime,
                abstain=int(abstain),
                boot_delta_mean=r["boot_delta_mean"],
                boot_delta_se=r["boot_delta_se"],
                delta_eto_snips=delta_eto,
                nll_true=nll_t,
                opc_true=r["opc_true"],
                dm_true=r["dm_true"],
                reg3=100 * (vstar3 - {"nll": nll_t, "opc": r["opc_true"], "dm": r["dm_true"]}[ship_pick]),
                false_dm=int(oracle2 == "opc" and ship_pick == "dm"),
            )
        )

    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    lines = [
        "# Cookbook Stage-1 — ABSTAIN + HYGIENE labels (offline)",
        "",
        f"n={n}. ABSTAIN if |boot Δ| ≤ {Z}·se; HYGIENE if DM win and Δ_ETO SNIPS≥1pp.",
        "",
        f"| regime | n |",
        f"|---|---:|",
    ]
    from collections import Counter
    c = Counter(r["regime"] for r in rows)
    for k, v in sorted(c.items()):
        lines.append(f"| {k} | {v} |")
    reg = np.mean([r["reg3"] for r in rows])
    fd = sum(r["false_dm"] for r in rows)
    fd_dm = [r for r in rows if r["ship_pick"] == "dm"]
    lines += [
        "",
        f"Mean reg3={reg:+.3f} pp. False-DM ships={fd}/{sum(r['ship_pick']=='dm' for r in rows)} "
        f"({100*fd/max(len(fd_dm),1):.0f}% of DM ships).",
        f"ABSTAIN rate={100*c['ABSTAIN']/n:.0f}%.",
        "",
        f"Wrote `{CSV}`.",
        "",
    ]
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
