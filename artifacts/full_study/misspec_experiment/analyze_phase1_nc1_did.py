"""NC1 DiD: D_nc1(γ*)-D(0). Reuses Phase-1 γ=0 (kind none) as baseline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase1_did import _load_tag  # noqa: E402


def main():
    root = Path("artifacts/full_study")
    out = Path("artifacts/full_study/misspec_experiment/phase1_nc1_did")
    out.mkdir(parents=True, exist_ok=True)
    g0 = _load_tag(root, "nlres_p1_rstar_g0")
    g0 = g0[g0.method.isin(["opc", "nll"])].copy()
    g0["gamma"] = 0.0
    nc1 = _load_tag(root, "nlres_p1_nc1_g0.5")
    nc1 = nc1[nc1.method.isin(["opc", "nll"])].copy()
    nc1["gamma"] = 0.5
    df = pd.concat([g0, nc1], ignore_index=True)
    wide = df.pivot_table(index=["seed", "gamma"], columns="method", values="greedy").reset_index()
    wide["D"] = wide["opc"] - wide["nll"]
    wide["D_pt"] = 100.0 * wide["D"]
    wide.to_csv(out / "D_by_seed_gamma.csv", index=False)
    g0d = wide[wide.gamma == 0.0].set_index("seed")["D"]
    gstar = wide[wide.gamma == 0.5].set_index("seed")["D"]
    common = sorted(set(g0d.index) & set(gstar.index))
    did_pt = 100.0 * (gstar.loc[common] - g0d.loc[common])
    n = len(did_pt)
    mean = float(did_pt.mean())
    se = float(did_pt.std(ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    lo, hi = mean - tcrit * se, mean + tcrit * se
    summary = dict(
        n_seeds=n, DiD_pt=mean, DiD_se=se, DiD_ci95=[lo, hi],
        go_abs_le_0_3=bool(abs(mean) <= 0.3),
        per_seed_DiD_pt=did_pt.loc[common].to_dict(),
        D_mean_g0=float(100.0 * g0d.loc[common].mean()),
        D_mean_gstar=float(100.0 * gstar.loc[common].mean()),
    )
    (out / "did_summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "NC1 DiD (negative control)",
        f"DiD = D_nc1(0.5) - D(0) = {mean:+.2f} pt   95% CI [{lo:+.2f}, {hi:+.2f}]",
        f"Go |DiD|<=0.3? {summary['go_abs_le_0_3']}",
        f"Mean D: γ0={summary['D_mean_g0']:+.2f}  γ*={summary['D_mean_gstar']:+.2f}",
        "Per-seed DiD (pt):",
        *[f"  seed {s}: {float(did_pt.loc[s]):+.2f}" for s in common],
    ]
    text = "\n".join(lines) + "\n"
    (out / "did_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
