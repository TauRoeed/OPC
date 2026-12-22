#!/usr/bin/env python3
"""Cookbook v1 — linear-only regression on existing snips_ship_rule_long.csv.

No GPU. Applies locked flowchart nodes 3–4 (DM vs OPC hyb ESS duel) and
scores regret / regime labels against chamber acceptance bars T1–T6,T8,T9.
MLP widen (T7/F4) is out of scope here — see PROTOCOL_DRAFT_offpolicy_cookbook.md.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("artifacts/full_study/misspec_experiment")
SRC = OUT / "snips_ship_rule_long.csv"
MD = OUT / "cookbook_v1_linear_SUMMARY.md"
CSV = OUT / "cookbook_v1_linear_long.csv"
TAU = 0.02


def load() -> list[dict]:
    rows = []
    for r in csv.DictReader(SRC.open()):
        for m in ("nll", "opc", "dm"):
            r[f"{m}_true"] = float(r[f"{m}_true"])
            r[f"{m}_snips"] = float(r[f"{m}_snips"])
            r[f"{m}_ginf"] = float(r[f"{m}_snips_ginf"])
            r[f"{m}_gess"] = float(r[f"{m}_gess_frac_inf"])
        r["panel"] = "N" if r["cell_id"].startswith("N") else "F"
        r["oracle2"] = "opc" if r["opc_true"] >= r["dm_true"] else "dm"
        r["oracle3"] = r["oracle"]
        r["vstar3"] = max(r["nll_true"], r["opc_true"], r["dm_true"])
        # cookbook pick
        def sc(m):
            return r[f"{m}_ginf"] if r[f"{m}_gess"] >= TAU else r[f"{m}_snips"]
        r["cook_pick"] = "opc" if sc("opc") >= sc("dm") else "dm"
        r["reg3"] = 100.0 * (r["vstar3"] - r[f"{r['cook_pick']}_true"])
        r["reg2"] = 100.0 * (
            max(r["opc_true"], r["dm_true"]) - r[f"{r['cook_pick']}_true"]
        )
        # oracle regime (lab): DR if opc best among linear 3; ETO if dm; NLL-special if nll
        if r["oracle3"] == "opc":
            r["oracle_regime"] = "DR"
        elif r["oracle3"] == "dm":
            r["oracle_regime"] = "ETO"
        else:
            r["oracle_regime"] = "NLL"  # true NLL best — cookbook still ships dm/opc
        r["cook_regime"] = "DR" if r["cook_pick"] == "opc" else "ETO"
        rows.append(r)
    return rows


def accept(rows: list[dict]) -> list[tuple[str, bool, str]]:
    tests = []

    def sub(pred):
        return [r for r in rows if pred(r)]

    # Pass bar 1: overall reg3 ≤ 0.50
    m = float(np.mean([r["reg3"] for r in rows]))
    tests.append(("P1_overall_reg3<=0.50", m <= 0.50, f"mean={m:+.3f}"))

    # P2: R* cells OPC pick ≥80%, reg≤0.15
    rstar = sub(lambda r: "rstar" in r["cell_id"] and r["panel"] == "F")
    if rstar:
        opc_rate = np.mean([r["cook_pick"] == "opc" for r in rstar])
        reg = float(np.mean([r["reg3"] for r in rstar]))
        tests.append(
            ("P2_Rstar_opc>=80%_reg<=0.15", opc_rate >= 0.80 and reg <= 0.15,
             f"opc_rate={100*opc_rate:.0f}% reg={reg:+.3f}")
        )

    # P3: γ=0 N≥25k false-DR ≤20%
    g0 = sub(lambda r: r["cell_id"] in ("F1_g0_n25k", "F1_g0_n100k"))
    if g0:
        # false-DR = pick OPC when DM better
        false_dr = np.mean([r["cook_pick"] == "opc" and r["oracle2"] == "dm" for r in g0])
        tests.append(
            ("P3_g0_largeN_falseDR<=20%", false_dr <= 0.20,
             f"false_dr={100*false_dr:.0f}% n={len(g0)}")
        )

    # P4: SoftAND γ=0.5 regret ≤0.25
    sa = sub(lambda r: r["cell_id"] == "F3_softand_g0.5")
    if sa:
        reg = float(np.mean([r["reg3"] for r in sa]))
        tests.append(("P4_softand_g0.5_reg<=0.25", reg <= 0.25, f"reg={reg:+.3f}"))

    # T8 sanity: N-panel when DM ships, NLL>OPC ≥80%
    n_dm = sub(lambda r: r["panel"] == "N" and r["cook_pick"] == "dm")
    if n_dm:
        rate = np.mean([r["nll_true"] > r["opc_true"] for r in n_dm])
        tests.append(
            ("T8_N_when_DM_ship_NLL>OPC>=80%", rate >= 0.80,
             f"rate={100*rate:.0f}% n={len(n_dm)}")
        )

    # T1: at F1_g0_n100k DM should often win (ETO-OK)
    f1 = sub(lambda r: r["cell_id"] == "F1_g0_n100k")
    if f1:
        # true DM≥OPC rate high; cookbook may still mis-pick — report both
        dm_true = np.mean([r["oracle2"] == "dm" for r in f1])
        tests.append(
            ("T1_F1_100k_oracle2_DM>=70%", dm_true >= 0.70,
             f"oracle2_dm={100*dm_true:.0f}% cook_dm={100*np.mean([r['cook_pick']=='dm' for r in f1]):.0f}%")
        )

    # hit2
    hit2 = float(np.mean([r["cook_pick"] == r["oracle2"] for r in rows]))
    tests.append(("hit2_vs_best_dm_opc", hit2 >= 0.70, f"hit2={100*hit2:.1f}%"))

    return tests


def main():
    rows = load()
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "cell_id", "panel", "family", "bias", "gamma", "train_size", "seed",
                "cook_pick", "cook_regime", "oracle2", "oracle3", "oracle_regime",
                "nll_true", "opc_true", "dm_true", "reg3", "reg2",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in w.fieldnames})

    tests = accept(rows)
    lines = [
        "# Cookbook v1 — linear regression (no GPU)",
        "",
        "Applies DM vs OPC hybrid-ESS SNIPS triage on `snips_ship_rule_long.csv`.",
        "MLP capacity ladder (T7/F4) not executed here.",
        "",
        f"n={len(rows)}. Mean reg3={np.mean([r['reg3'] for r in rows]):+.3f} pp. "
        f"hit2={100*np.mean([r['cook_pick']==r['oracle2'] for r in rows]):.1f}%.",
        "",
        "## Acceptance",
        "",
        "| test | pass | detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in tests:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    n_pass = sum(ok for _, ok, _ in tests)
    lines += [
        "",
        f"**{n_pass}/{len(tests)} passed.**",
        "",
        "## By cell",
        "",
        "| cell | n | DM% | hit2% | mean reg3 | oracle regimes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    by = defaultdict(list)
    for r in rows:
        by[r["cell_id"]].append(r)
    for c in sorted(by):
        rs = by[c]
        lines.append(
            f"| {c} | {len(rs)} | {100*np.mean([r['cook_pick']=='dm' for r in rs]):.0f} | "
            f"{100*np.mean([r['cook_pick']==r['oracle2'] for r in rs]):.0f} | "
            f"{np.mean([r['reg3'] for r in rs]):+.3f} | "
            f"{dict(Counter(r['oracle_regime'] for r in rs))} |"
        )
    lines += [
        "",
        "## Regime confusion (cook \\ oracle ETO/DR; NLL-oracle rows still get ETO/DR ship)",
        "",
    ]
    # collapse NLL oracle into note
    for o in ("ETO", "DR", "NLL"):
        for p in ("ETO", "DR"):
            n = sum(r["oracle_regime"] == o and r["cook_regime"] == p for r in rows)
            if n:
                lines.append(f"- oracle {o} → cook {p}: {n}")
    lines.append("")
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {MD}")


if __name__ == "__main__":
    main()
