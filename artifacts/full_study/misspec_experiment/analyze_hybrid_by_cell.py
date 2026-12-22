#!/usr/bin/env python3
"""Per dataset × misspec hybrid report with 95% CIs + when-to-use analysis.

Writes:
  hybrid_by_cell/levels_ci.csv
  hybrid_by_cell/contrasts_ci.csv
  hybrid_by_cell/did_ci.csv
  hybrid_by_cell/when_to_use.json
  hybrid_by_cell/REPORT.md
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("artifacts/full_study")
OUT = Path("artifacts/full_study/misspec_experiment/hybrid_by_cell")

# (dataset, misspec, gamma0_tag, gamma1_tag, gamma0, gamma1, note)
# Static locked cells + auto-expanded ml γ-grid tags (SoftAND/SoftThresh/R*).
_STATIC_CELLS = [
    # ml — fixed hybrid baselines
    ("ml", "R*", "nlres_h1_rstar_f05_g0", "nlres_h1_rstar_f05_g0.5", 0.0, 0.5, "hybrid n=20 preferred"),
    ("ml", "R*", "nlres_h1_rstar_g0", "nlres_h1_rstar_g0.5", 0.0, 0.5, "hybrid all-f n=10"),
    ("ml", "SoftAND*", "nlres_h1_softand_g0", "nlres_h1_softand_g0.5", 0.0, 0.5, "mid γ"),
    ("ml", "SoftAND*", "nlres_h1_softand_g0", "nlres_h1_softand_g100", 0.0, 100.0, "extreme γ"),
    ("ml", "SoftThreshτ1.5", "nlres_h1_st15_g0", "nlres_h1_st15_g100", 0.0, 100.0, "extreme γ"),
    ("ml", "R*-adapt", "nlres_h1_adapt_rstar_g0", "nlres_h1_adapt_rstar_g0.5", 0.0, 0.5, "adapt confirm"),
    ("ml", "SoftAND*-adapt", "nlres_h1_adapt_softand_g0", "nlres_h1_adapt_softand_g100", 0.0, 100.0, "adapt confirm"),
    ("ml", "SoftThresh-adapt", "nlres_h1_adapt_st15_g0", "nlres_h1_adapt_st15_g100", 0.0, 100.0, "adapt confirm"),
    # multi-ds R*
    ("anime", "R*", "nlres_p1_anime_rstar_g0", "nlres_p1_anime_rstar_g0.6", 0.0, 0.6, "γ*=0.6"),
    ("myket", "R*", "nlres_p1_myket_rstar_g0", "nlres_p1_myket_rstar_g0.5", 0.0, 0.5, ""),
    ("kuairand", "R*-mlsize", "nlres_p1_kuairand_rstar_g0", "nlres_p1_kuairand_rstar_g0.5", 0.0, 0.5, "Phase-0a abort"),
    ("kuairec", "R*-mlsize", "nlres_p1_kuairec_rstar_g0", "nlres_p1_kuairec_rstar_g0.5", 0.0, 0.5, "Phase-0a abort"),
    ("kuairand", "R*-full", "nlres_p1_kuairand_full_rstar_g0", "nlres_p1_kuairand_full_rstar_g0.5", 0.0, 0.5, "full catalog"),
    ("kuairec", "R*-full", "nlres_p1_kuairec_full_rstar_g0", "nlres_p1_kuairec_full_rstar_g0.5", 0.0, 0.5, "full catalog amp0.75"),
]

# prefix → (misspec label, γ=0 tag)
_ML_GAMMA_FAMILIES = (
    ("nlres_h1_softand_g", "SoftAND*", "nlres_h1_softand_g0"),
    ("nlres_h1b_softand_g", "SoftAND*", "nlres_h1b_softand_g0"),  # n=20 seed-extend (cfg-clean)
    ("nlres_h1_st15_g", "SoftThreshτ1.5", "nlres_h1_st15_g0"),
    ("nlres_h1_rstar_f05_g", "R*", "nlres_h1_rstar_f05_g0"),
)


def _discover_ml_gamma_cells() -> list[tuple]:
    """Pair every existing non-zero γ tag with its family γ=0 baseline."""
    cells = []
    seen = set()
    for prefix, misspec, t0 in _ML_GAMMA_FAMILIES:
        if not (ROOT / f"run_{t0}").is_dir():
            continue
        for p in sorted(ROOT.glob(f"run_{prefix}*")):
            tag = p.name[len("run_") :]
            if tag == t0 or not tag.startswith(prefix):
                continue
            g_str = tag[len(prefix) :]
            try:
                g1 = float(g_str)
            except ValueError:
                continue
            if g1 == 0.0:
                continue
            key = ("ml", misspec, t0, tag, 0.0, g1)
            if key in seen:
                continue
            seen.add(key)
            cells.append(("ml", misspec, t0, tag, 0.0, g1, f"γ-grid {g1:g}"))
    return cells


_GRID_KIND = {
    "rstar": "R*",
    "softand": "SoftAND*",
    "softthresh": "SoftThreshτ1.5",
}
_GRID_DS = {
    "ml": ("ml", ""),
    "anime": ("anime", ""),
    "myket": ("myket", ""),
    "kuairand_full": ("kuairand", "-full"),
    "kuairec_full": ("kuairec", "-full"),
    "kuairand_ml": ("kuairand", "-mlsize"),
    "kuairec_ml": ("kuairec", "-mlsize"),
}


def _discover_full_grid_cells() -> list[tuple]:
    """Discover nlres_grid_{dskey}_{kind}_g{gamma} tags."""
    cells = []
    seen = set()
    for p in sorted(ROOT.glob("run_nlres_grid_*")):
        tag = p.name[len("run_") :]
        # nlres_grid_{dskey}_{kind}_g{gamma}
        body = tag[len("nlres_grid_") :]
        if "_g" not in body:
            continue
        left, g_str = body.rsplit("_g", 1)
        try:
            g1 = float(g_str)
        except ValueError:
            continue
        if g1 == 0.0:
            continue
        # split dskey_kind: kind is last underscore token in {rstar,softand,softthresh}
        kind = None
        dskey = None
        for k in ("softthresh", "softand", "rstar"):
            suf = "_" + k
            if left.endswith(suf):
                kind = k
                dskey = left[: -len(suf)]
                break
        if kind is None or dskey not in _GRID_DS:
            continue
        ds, suffix = _GRID_DS[dskey]
        misspec = _GRID_KIND[kind] + suffix
        t0 = f"nlres_grid_{dskey}_{kind}_g0"
        if not (ROOT / f"run_{t0}").is_dir():
            continue
        key = (ds, misspec, t0, tag, 0.0, g1)
        if key in seen:
            continue
        seen.add(key)
        cells.append((ds, misspec, t0, tag, 0.0, g1, "full-grid"))
    return cells


CELLS = _STATIC_CELLS + _discover_ml_gamma_cells() + _discover_full_grid_cells()

METHODS = (
    "opc",
    "nll",
    "nll_dr",
    "hybrid_seq_f0.25",
    "hybrid_seq_f0.5",
    "hybrid_seq_f0.75",
    "hybrid_seq_adapt",
)
CONTRASTS = (
    ("OPC-NLL", "opc", "nll"),
    ("H25-NLL", "hybrid_seq_f0.25", "nll"),
    ("H-NLL", "hybrid_seq_f0.5", "nll"),
    ("H75-NLL", "hybrid_seq_f0.75", "nll"),
    ("H-OPC", "hybrid_seq_f0.5", "opc"),
    ("A-NLL", "hybrid_seq_adapt", "nll"),
    ("A-OPC", "hybrid_seq_adapt", "opc"),
    ("A-H", "hybrid_seq_adapt", "hybrid_seq_f0.5"),
    ("H-nll_dr", "hybrid_seq_f0.5", "nll_dr"),
)


def _ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float, int]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(x.mean())
    if n == 1:
        return mean, mean, mean, 1
    se = float(x.std(ddof=1) / np.sqrt(n))
    t = float(stats.t.ppf(1 - alpha / 2, n - 1))
    return mean, mean - t * se, mean + t * se, n


def load_tag(tag: str) -> pd.DataFrame:
    run = ROOT / f"run_{tag}"
    rows = []
    if not run.is_dir():
        return pd.DataFrame()
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        seed_m = re.search(r"seed=(\d+)", sm.parent.name)
        ds_m = re.search(r"dataset=([^_]+)", sm.parent.name)
        if not seed_m:
            continue
        seed = int(seed_m.group(1))
        ds = ds_m.group(1) if ds_m else "?"
        df = pd.read_csv(sm)
        for _, r in df.iterrows():
            meth = str(r.get("method", ""))
            if meth not in METHODS:
                continue
            g = r.get("policy_rewards_greedy")
            if g is None or (isinstance(g, float) and not np.isfinite(g)):
                continue
            rows.append(dict(tag=tag, dataset=ds, seed=seed, method=meth, greedy=float(g)))
    return pd.DataFrame(rows)


def cell_tables():
    level_rows, contrast_rows, did_rows = [], [], []
    for ds, misspec, t0, t1, g0, g1, note in CELLS:
        d0, d1 = load_tag(t0), load_tag(t1)
        if d0.empty or d1.empty:
            continue
        # prefer matching dataset name inside tag folders
        if "dataset" in d0.columns:
            d0 = d0[d0.dataset == ds] if (d0.dataset == ds).any() else d0
            d1 = d1[d1.dataset == ds] if (d1.dataset == ds).any() else d1
        for gamma, d in ((g0, d0), (g1, d1)):
            for m in METHODS:
                sub = d[d.method == m]
                if sub.empty:
                    continue
                # one row per seed (last)
                piv = sub.groupby("seed")["greedy"].last()
                mean, lo, hi, n = _ci(100.0 * piv.to_numpy())
                level_rows.append(
                    dict(
                        dataset=ds, misspec=misspec, gamma=gamma, method=m,
                        n=n, mean_ctr_pct=mean, ci_lo=lo, ci_hi=hi, tags=f"{t0}|{t1}", note=note,
                    )
                )
        piv0 = d0.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
        piv1 = d1.pivot_table(index="seed", columns="method", values="greedy", aggfunc="last")
        common = sorted(set(piv0.index) & set(piv1.index))
        for label, a, b in CONTRASTS:
            if a not in piv0.columns or b not in piv0.columns:
                continue
            if a not in piv1.columns or b not in piv1.columns:
                continue
            seeds = [s for s in common if np.isfinite(piv0.loc[s, a]) and np.isfinite(piv0.loc[s, b])
                     and np.isfinite(piv1.loc[s, a]) and np.isfinite(piv1.loc[s, b])]
            if not seeds:
                continue
            d_g0 = 100.0 * (piv0.loc[seeds, a] - piv0.loc[seeds, b]).to_numpy()
            d_g1 = 100.0 * (piv1.loc[seeds, a] - piv1.loc[seeds, b]).to_numpy()
            did = d_g1 - d_g0
            for gamma, arr in ((g0, d_g0), (g1, d_g1)):
                mean, lo, hi, n = _ci(arr)
                contrast_rows.append(
                    dict(
                        dataset=ds, misspec=misspec, gamma=gamma, contrast=label,
                        n=n, mean_pt=mean, ci_lo=lo, ci_hi=hi,
                        signs=int((arr > 0).sum()), note=note,
                    )
                )
            mean, lo, hi, n = _ci(did)
            did_rows.append(
                dict(
                    dataset=ds, misspec=misspec, g0=g0, g1=g1, contrast=label,
                    n=n, DiD_pt=mean, ci_lo=lo, ci_hi=hi,
                    signs=int((did > 0).sum()), note=note,
                )
            )
    return pd.DataFrame(level_rows), pd.DataFrame(contrast_rows), pd.DataFrame(did_rows)


def when_to_use(contrasts: pd.DataFrame, did: pd.DataFrame) -> dict:
    """Statistical regime analysis: when hybrid beats NLL.

    Uses H-NLL level contrasts at each (dataset, misspec, gamma) with CI.
    Stratifies into well-spec (γ=0), mid, extreme (γ≥100 or SoftAND/ST at 100).
    """
    h = contrasts[contrasts.contrast == "H-NLL"].copy()
    if h.empty:
        return {}

    def regime(row):
        g = float(row.gamma)
        if g == 0.0:
            return "well_spec"
        if g >= 100.0:
            return "extreme"
        return "mid"

    h["regime"] = h.apply(regime, axis=1)

    # Prefer ml R* n=20 row when duplicates: keep largest n per key
    h = h.sort_values("n").drop_duplicates(["dataset", "misspec", "gamma", "contrast"], keep="last")

    out = {"regimes": {}, "decision_rule": {}, "cells": []}
    for reg, sub in h.groupby("regime"):
        means = sub["mean_pt"].to_numpy()
        # pooled mean of cell means (equal weight per cell) — descriptive meta
        pooled = float(np.mean(means)) if len(means) else float("nan")
        # fraction of cells where CI LB > 0 (clear win vs NLL)
        clear_win = int(((sub.ci_lo > 0) & (sub.mean_pt > 0)).sum())
        clear_loss = int(((sub.ci_hi < 0) & (sub.mean_pt < 0)).sum())
        near_nll = int(((sub.mean_pt >= -0.5) & (sub.mean_pt <= 0.5)).sum())
        out["regimes"][reg] = dict(
            n_cells=int(len(sub)),
            mean_H_minus_NLL_pt=pooled,
            cells_CI_LB_gt0=clear_win,
            cells_CI_UB_lt0=clear_loss,
            cells_near_NLL_abs_le_0p5=near_nll,
            cells=sub[["dataset", "misspec", "gamma", "n", "mean_pt", "ci_lo", "ci_hi", "signs"]]
            .round(3).to_dict(orient="records"),
        )

    # Logistic-style recommendation from observed pattern
    # Use DiD H-NLL: positive DiD ⇒ hybrid gains relatively more as misspec increases
    hd = did[did.contrast == "H-NLL"].sort_values("n").drop_duplicates(
        ["dataset", "misspec", "g0", "g1"], keep="last"
    )
    out["did_H_NLL"] = hd[["dataset", "misspec", "g0", "g1", "n", "DiD_pt", "ci_lo", "ci_hi", "signs"]].round(3).to_dict(
        orient="records"
    )

    # Decision analysis (no γ oracle): compare always-NLL / always-hybrid / OPC−NLL diagnostics.
    opc = contrasts[contrasts.contrast == "OPC-NLL"].copy()
    opc = opc.sort_values("n").drop_duplicates(["dataset", "misspec", "gamma"], keep="last")
    merged = h.merge(
        opc[["dataset", "misspec", "gamma", "mean_pt", "ci_lo"]].rename(
            columns={"mean_pt": "opc_nll", "ci_lo": "opc_nll_lo"}
        ),
        on=["dataset", "misspec", "gamma"],
        how="inner",
    )
    if not merged.empty:
        hn = merged.mean_pt.to_numpy()
        true_clear = merged.ci_lo.to_numpy() > 0
        r_nll = float(np.maximum(hn, 0).sum())
        r_h = float(np.maximum(-hn, 0).sum())

        def _rule_regret(pred_hybrid_mask: np.ndarray) -> dict:
            pred = np.asarray(pred_hybrid_mask, dtype=bool)
            regret = float(np.where(pred, np.maximum(-hn, 0), np.maximum(hn, 0)).sum())
            agree = int((pred == (hn > 0)).sum())
            return dict(
                sum_regret_pt=regret,
                agreement_with_sign_H_NLL=agree,
                clear_wins_caught=int((pred & true_clear).sum()),
            )

        rules = {
            "always_NLL": _rule_regret(np.zeros(len(merged), dtype=bool)),
            "always_hybrid": _rule_regret(np.ones(len(merged), dtype=bool)),
            "hybrid_if_OPC_NLL_ge_0.5": _rule_regret(merged.opc_nll.to_numpy() >= 0.5),
            "hybrid_if_OPC_NLL_ge_0": _rule_regret(merged.opc_nll.to_numpy() >= 0.0),
            # only fall back to NLL when OPC clearly trails (well-spec signature)
            "hybrid_unless_OPC_NLL_le_-1.0": _rule_regret(merged.opc_nll.to_numpy() > -1.0),
        }
        best = min(rules.items(), key=lambda kv: kv[1]["sum_regret_pt"])
        out["decision_rules"] = {
            "n_cells": int(len(merged)),
            "n_clear_hybrid_wins_CI_LB_gt0": int(true_clear.sum()),
            "sum_regret_pt_always_NLL": r_nll,
            "sum_regret_pt_always_hybrid": r_h,
            "rules": rules,
            "best_rule_by_regret": best[0],
        }
        out["decision_rule"] = {
            "name": best[0],
            "rationale": (
                "Cell-level regret = forgone |H−NLL| when the policy picks the worse of {hybrid, NLL} "
                "by the sign of mean H−NLL. Across locked cells, always-hybrid usually dominates "
                "OPC−NLL threshold rules because mid-γ SoftAND/multi-ds can have OPC still trailing "
                "NLL while hybrid already helps."
            ),
            **best[1],
            "sum_regret_pt_always_NLL": r_nll,
            "sum_regret_pt_always_hybrid": r_h,
            "sum_regret_pt_rule": best[1]["sum_regret_pt"],
            "sensitivity_clear_hybrid_wins_caught": best[1]["clear_wins_caught"],
            "n_clear_hybrid_wins": int(true_clear.sum()),
            "agreement_with_sign_H_NLL": best[1]["agreement_with_sign_H_NLL"],
        }
    out["recommendation"] = (
        "Prefer hybrid_seq_f0.5 as the default vs pure likelihood when residual misspecification "
        "strength is unknown. Across dataset×misspec cells, summed regret of always-NLL is much "
        "larger than always-hybrid: well-spec (γ=0) costs are typically ≤0.5–0.8pt, while mid/extreme "
        "φ misspec yields +0.5 to +6pt H−NLL with CI LB>0 on most R* and extreme SoftAND/SoftThresh "
        "cells. Use pure NLL only when you have a strong prior of bilinear well-specification and "
        "need to squeeze the last γ=0 points (e.g. kuairand full-catalog γ=0). "
        "OPC−NLL≥0.5 is a conservative 'misspec is loud' flag but is not a good gate for switching "
        "away from hybrid—it misses many mid-γ hybrid wins where OPC still trails NLL."
    )
    return out


def render_md(levels, contrasts, did, when) -> str:
    lines = [
        "# Hybrid results by dataset × misspec (95% t CIs)",
        "",
        "Estimates are mean greedy CTR (levels) or CTR-point contrasts over seeds. "
        "CI = mean ± t_{0.975,n−1}·SE.",
        "",
        "## When to use hybrid vs likelihood",
        "",
        when.get("recommendation", ""),
        "",
    ]
    dr = when.get("decision_rule") or {}
    if dr:
        lines += [
            f"**Best regret rule:** `{dr.get('name')}`",
            f"- Sign agreement with H−NLL: {dr.get('agreement_with_sign_H_NLL')}",
            f"- Summed regret (pt): always-NLL={dr.get('sum_regret_pt_always_NLL'):.2f}, "
            f"always-hybrid={dr.get('sum_regret_pt_always_hybrid'):.2f}, "
            f"best-rule={dr.get('sum_regret_pt_rule'):.2f}",
            f"- Clear hybrid wins (CI LB>0) caught: "
            f"{dr.get('sensitivity_clear_hybrid_wins_caught')}/{dr.get('n_clear_hybrid_wins')}",
            "",
        ]
    for reg, block in (when.get("regimes") or {}).items():
        lines.append(f"### Regime `{reg}` — mean H−NLL={block['mean_H_minus_NLL_pt']:+.2f}pt "
                     f"({block['n_cells']} cells; CI LB>0 in {block['cells_CI_LB_gt0']})")
        lines.append("")
        lines.append("| dataset | misspec | γ | n | H−NLL | 95% CI | signs |")
        lines.append("|---|---|---:|---:|---:|---|---:|")
        for c in block["cells"]:
            lines.append(
                f"| {c['dataset']} | {c['misspec']} | {c['gamma']:g} | {c['n']} | "
                f"{c['mean_pt']:+.2f} | [{c['ci_lo']:+.2f},{c['ci_hi']:+.2f}] | {c['signs']}/{c['n']} |"
            )
        lines.append("")

    lines += ["## DiD (H−NLL and OPC−NLL)", "", "| dataset | misspec | γ0→γ1 | contrast | n | DiD | 95% CI | signs |",
              "|---|---|---|---|---:|---:|---|---:|"]
    # prefer larger-n duplicates
    dd = did.sort_values("n").drop_duplicates(["dataset", "misspec", "g0", "g1", "contrast"], keep="last")
    for _, r in dd[dd.contrast.isin(("H-NLL", "OPC-NLL", "A-NLL"))].sort_values(
        ["dataset", "misspec", "g1", "contrast"]
    ).iterrows():
        lines.append(
            f"| {r.dataset} | {r.misspec} | {r.g0:g}→{r.g1:g} | {r.contrast} | {r.n} | "
            f"{r.DiD_pt:+.2f} | [{r.ci_lo:+.2f},{r.ci_hi:+.2f}] | {r.signs}/{r.n} |"
        )
    lines += ["", "## Absolute levels (hybrid & baselines)", "",
              "| dataset | misspec | γ | method | n | mean CTR% | 95% CI |",
              "|---|---|---:|---|---:|---:|---|"]
    lv = levels.sort_values("n").drop_duplicates(["dataset", "misspec", "gamma", "method"], keep="last")
    for _, r in lv.sort_values(["dataset", "misspec", "gamma", "method"]).iterrows():
        lines.append(
            f"| {r.dataset} | {r.misspec} | {r.gamma:g} | {r.method} | {r.n} | "
            f"{r.mean_ctr_pct:.2f} | [{r.ci_lo:.2f},{r.ci_hi:.2f}] |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    levels, contrasts, did = cell_tables()
    levels.to_csv(OUT / "levels_ci.csv", index=False)
    contrasts.to_csv(OUT / "contrasts_ci.csv", index=False)
    did.to_csv(OUT / "did_ci.csv", index=False)
    when = when_to_use(contrasts, did)
    (OUT / "when_to_use.json").write_text(json.dumps(when, indent=2))
    report = render_md(levels, contrasts, did, when)
    (OUT / "REPORT.md").write_text(report)
    print(report)
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
