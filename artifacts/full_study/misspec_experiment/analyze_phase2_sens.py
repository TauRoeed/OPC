"""Summarize Phase-2 sensitivities vs Phase-1 primary arms (seeds 300-304)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("artifacts/full_study")
OUT = Path("artifacts/full_study/misspec_experiment/phase2_sens")
SEEDS = list(range(300, 305))


def load_method(tag: str, method: str) -> pd.Series:
    rows = {}
    for sm in (ROOT / f"run_{tag}").glob("dataset=*/summary_metrics.csv"):
        seed = int(str(sm.parent.name).split("seed=")[1].split("__")[0])
        if seed not in SEEDS:
            continue
        df = pd.read_csv(sm)
        rows[seed] = float(df[df.method == method].iloc[-1]["policy_rewards_greedy"])
    return pd.Series(rows).sort_index()


def did(d_star: pd.Series, d0: pd.Series) -> dict:
    common = sorted(set(d_star.index) & set(d0.index))
    x = 100.0 * (d_star.loc[common] - d0.loc[common])
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
    tcrit = float(stats.t.ppf(0.975, n - 1)) if n >= 2 else float("nan")
    return dict(n=n, mean=mean, ci=[mean - tcrit * se, mean + tcrit * se],
                signs=int((x > 0).sum()), per_seed=x.to_dict())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # harmonic DiD
    opc0 = load_method("nlres_p2sens_harm_g0", "opc")
    nll0 = load_method("nlres_p2sens_harm_g0", "nll")
    opc5 = load_method("nlres_p2sens_harm_g0.5", "opc")
    nll5 = load_method("nlres_p2sens_harm_g0.5", "nll")
    harm = did(opc5 - nll5, opc0 - nll0)

    # primary Phase-1 on same seeds for comparison
    p_opc0 = load_method("nlres_p1_rstar_g0", "opc")
    p_nll0 = load_method("nlres_p1_rstar_g0", "nll")
    p_opc5 = load_method("nlres_p1_rstar_g0.5", "opc")
    p_nll5 = load_method("nlres_p1_rstar_g0.5", "nll")
    primary = did(p_opc5 - p_nll5, p_opc0 - p_nll0)

    oracle = load_method("nlres_p2sens_oracle_g0.5", "opc")
    ips = load_method("nlres_p2sens_ips_g0.5", "opc")

    summary = dict(
        harmonic_DiD=harm,
        primary_DiD_same_seeds=primary,
        at_gamma_star_pct=dict(
            primary_opc=float(100 * p_opc5.mean()),
            primary_nll=float(100 * p_nll5.mean()),
            harmonic_opc=float(100 * opc5.mean()),
            harmonic_nll=float(100 * nll5.mean()),
            oracle_opc=float(100 * oracle.mean()),
            ips_opc=float(100 * ips.mean()),
            oracle_minus_primary_opc=float(100 * (oracle - p_opc5).mean()),
            ips_minus_primary_opc=float(100 * (ips - p_opc5).mean()),
            oracle_minus_nll=float(100 * (oracle - p_nll5).mean()),
            ips_minus_nll=float(100 * (ips - p_nll5).mean()),
        ),
    )
    (OUT / "sens_summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "Phase-2 sensitivities (seeds 300-304)",
        f"Primary DiD (same seeds): {primary['mean']:+.2f} pt  signs {primary['signs']}/{primary['n']}",
        f"Harmonic DiD:             {harm['mean']:+.2f} pt  CI [{harm['ci'][0]:+.2f}, {harm['ci'][1]:+.2f}]  "
        f"signs {harm['signs']}/{harm['n']}",
        "",
        "Levels at γ* (greedy CTR %):",
        f"  primary OPC {summary['at_gamma_star_pct']['primary_opc']:+.2f}   NLL {summary['at_gamma_star_pct']['primary_nll']:+.2f}",
        f"  harmonic OPC {summary['at_gamma_star_pct']['harmonic_opc']:+.2f}  NLL {summary['at_gamma_star_pct']['harmonic_nll']:+.2f}",
        f"  oracle OPC {summary['at_gamma_star_pct']['oracle_opc']:+.2f}   vs NLL {summary['at_gamma_star_pct']['oracle_minus_nll']:+.2f}",
        f"  IPS OPC {summary['at_gamma_star_pct']['ips_opc']:+.2f}      vs NLL {summary['at_gamma_star_pct']['ips_minus_nll']:+.2f}",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "sens_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
