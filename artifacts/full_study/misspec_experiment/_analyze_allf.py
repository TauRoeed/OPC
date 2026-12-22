from pathlib import Path
import pandas as pd, json, numpy as np
from scipy import stats


def load(tag):
    run = Path("artifacts/full_study") / f"run_{tag}"
    gamma = float(tag.rsplit("_g", 1)[-1])
    rows = []
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        df = pd.read_csv(sm)
        seed = int(str(sm.parent.name).split("seed=")[1].split("__")[0])
        for method, g in df.groupby("method", sort=False):
            r = g.iloc[-1]
            if int(r.get("train_size", 0) or 0) <= 0:
                continue
            rows.append(dict(
                tag=tag, gamma=gamma, seed=seed, method=str(method),
                greedy=float(r.policy_rewards_greedy),
            ))
    return pd.DataFrame(rows)


def report(tags, label, out_prefix):
    df = pd.concat([load(t) for t in tags], ignore_index=True)
    outdir = Path("artifacts/full_study/misspec_experiment/hybrid_seq_h1")
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / f"{out_prefix}_arm_values_allf.csv", index=False)
    lines = [f"### {label} all f ###"]
    summary = {}
    hybrids = ["hybrid_seq_f0.25", "hybrid_seq_f0.5", "hybrid_seq_f0.75"]
    for gamma in sorted(df.gamma.unique()):
        piv = df[df.gamma == gamma].pivot_table(index="seed", columns="method", values="greedy")
        means = {m: float(100 * piv[m].mean()) for m in piv.columns}
        lines.append(
            f"gamma={gamma:g} mean CTR pt: "
            + ", ".join(f"{m}={means[m]:.2f}" for m in sorted(means))
        )
        gsum = {"means_pt": means, "hybrids": {}}
        for h in hybrids:
            if h not in piv.columns:
                continue
            hs = {}
            for base in ("nll", "opc", "nll_dr"):
                if base not in piv.columns:
                    continue
                d = 100 * (piv[h] - piv[base])
                n = int(d.notna().sum())
                mean = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
                tcrit = float(stats.t.ppf(0.975, n - 1)) if n >= 2 else float("nan")
                lo, hi = (mean - tcrit * se, mean + tcrit * se) if n >= 2 else (float("nan"), float("nan"))
                hs[f"vs_{base}"] = dict(mean=mean, ci95=[lo, hi], signs=int((d > 0).sum()), n=n)
                lines.append(
                    f"  {h} vs {base}: {mean:+.2f} CI[{lo:+.2f},{hi:+.2f}] "
                    f"signs {int((d > 0).sum())}/{n}"
                )
            vn = hs.get("vs_nll", {})
            if gamma == 0 and vn:
                lines.append(f"  {h} G_well? {vn['mean'] >= -0.5}")
            if gamma in (0.5, 100.0) and vn:
                g_m = vn["mean"] >= 0.5 and vn["ci95"][0] > 0 and vn["signs"] >= 7
                lines.append(f"  {h} G_misspec? {g_m}")
            gsum["hybrids"][h] = hs
        summary[str(gamma)] = gsum
        lines.append("")
    text = "\n".join(lines) + "\n"
    (outdir / f"{out_prefix}_allf_report.txt").write_text(text)
    (outdir / f"{out_prefix}_allf_summary.json").write_text(json.dumps(summary, indent=2))
    print(text)
    return summary


if __name__ == "__main__":
    s = report(
        ["nlres_h1_softand_g0", "nlres_h1_softand_g0.5", "nlres_h1_softand_g100"],
        "SoftAND*", "softand",
    )
    r = report(
        ["nlres_h1_rstar_g0", "nlres_h1_rstar_g0.5"],
        "R*", "rstar",
    )
    Path("artifacts/full_study/misspec_experiment/hybrid_seq_h1/allf_combined.json").write_text(
        json.dumps({"softand": s, "rstar": r}, indent=2)
    )
