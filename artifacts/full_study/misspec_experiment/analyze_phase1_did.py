"""Phase-1 DiD: D(γ)=V(OPC)-V(NLL), DiD=D(γ*)-D(0). Phone-safe plain text."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def _load_tag(root: Path, tag: str) -> pd.DataFrame:
    run = root / f"run_{tag}"
    rows = []
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        df = pd.read_csv(sm)
        # keep last row per method (selected summary; slim may duplicate opc rows)
        for method, g in df.groupby("method", sort=False):
            r = g.iloc[-1]
            rows.append(dict(
                tag=tag, method=str(method),
                seed=int(str(sm.parent.name).split("seed=")[1].split("__")[0]),
                gamma=_gamma_from_tag(tag),
                greedy=float(r["policy_rewards_greedy"]),
                folder=sm.parent.name,
            ))
    return pd.DataFrame(rows)


def _gamma_from_tag(tag: str) -> float:
    # nlres_p1_rstar_g0 / g0.5 / g0.25
    part = tag.rsplit("_g", 1)[-1]
    return float(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/full_study")
    ap.add_argument("--tags", nargs="+",
                    default=["nlres_p1_rstar_g0", "nlres_p1_rstar_g0.25", "nlres_p1_rstar_g0.5"])
    ap.add_argument("--out", default="artifacts/full_study/misspec_experiment/phase1_did")
    ap.add_argument("--gamma-star", type=float, default=0.5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames = [_load_tag(Path(args.root), t) for t in args.tags]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "arm_values.csv", index=False)

    # pivot OPC vs NLL
    wide = df[df.method.isin(["opc", "nll"])].pivot_table(
        index=["seed", "gamma"], columns="method", values="greedy").reset_index()
    wide["D"] = wide["opc"] - wide["nll"]
    wide["D_pt"] = 100.0 * wide["D"]
    wide.to_csv(out / "D_by_seed_gamma.csv", index=False)

    g0 = wide[wide.gamma == 0.0].set_index("seed")["D"]
    gstar = wide[wide.gamma == float(args.gamma_star)].set_index("seed")["D"]
    common = sorted(set(g0.index) & set(gstar.index))
    did = (gstar.loc[common] - g0.loc[common])
    did_pt = 100.0 * did

    n = len(did_pt)
    mean = float(did_pt.mean()) if n else float("nan")
    if n >= 2:
        se = float(did_pt.std(ddof=1) / np.sqrt(n))
        tcrit = float(stats.t.ppf(0.975, n - 1))
        lo, hi = mean - tcrit * se, mean + tcrit * se
    else:
        se = lo = hi = float("nan")
    signs = int((did_pt > 0).sum()) if n else 0

    # per-gamma mean D
    by_g = wide.groupby("gamma").agg(D_mean=("D_pt", "mean"), D_sd=("D_pt", "std"), n=("D_pt", "count"))

    # also DM / NLL_DR for kill switches
    extras = {}
    for m in ("dm", "nll_dr"):
        if m not in df.method.values:
            continue
        w = df[df.method.isin(["opc", m])].pivot_table(index=["seed", "gamma"], columns="method", values="greedy")
        if "opc" not in w.columns or m not in w.columns:
            continue
        extras[m] = (100.0 * (w["opc"] - w[m])).groupby(level=1).mean().to_dict()

    summary = dict(
        n_seeds=n, gamma_star=float(args.gamma_star),
        DiD_pt=mean, DiD_se=se, DiD_ci95=[lo, hi],
        sign_positive=signs, sign_total=n,
        go_point_ge_0_5=bool(mean >= 0.5) if n else False,
        go_ci_lb_positive=bool(lo > 0) if n >= 2 else False,
        go_signs_ge_7_of_10=bool(signs >= 7 and n >= 10),
        D_by_gamma_pt=by_g.reset_index().to_dict(orient="records"),
        per_seed_DiD_pt=did_pt.loc[common].to_dict(),
        opc_minus_extras_mean_D_pt=extras,
        abort=not (n >= 2),
    )
    (out / "did_summary.json").write_text(json.dumps(summary, indent=2))

    lines = []
    lines.append("Phase-1 DiD (misspec-DR-v1)")
    lines.append(f"D(gamma) = V(OPC/DR) - V(NLL/NLL)   [exact greedy CTR]")
    lines.append(f"DiD = D(gamma*) - D(0)   gamma*={args.gamma_star}")
    lines.append("")
    lines.append("Mean D by gamma (CTR points):")
    for _, r in by_g.reset_index().iterrows():
        lines.append(f"  gamma={r.gamma:g}:  D={r.D_mean:+.2f} pt  (sd={r.D_sd:.2f}, n={int(r.n)})")
    lines.append("")
    lines.append(f"DiD = {mean:+.2f} pt   95% CI [{lo:+.2f}, {hi:+.2f}]   signs {signs}/{n}")
    lines.append(f"Go checks: point>=0.5? {summary['go_point_ge_0_5']}  "
                 f"CI_LB>0? {summary['go_ci_lb_positive']}  "
                 f"signs>=7/10? {summary['go_signs_ge_7_of_10']}")
    lines.append("")
    lines.append("Per-seed DiD (pt):")
    for s in common:
        lines.append(f"  seed {s}: {100.0 * float(did.loc[s]):+.2f}")
    text = "\n".join(lines) + "\n"
    (out / "did_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
