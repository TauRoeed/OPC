"""Kuai full-catalog Phase-1: absolute greedy CTR % and DiDs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("artifacts/full_study")
OUT = Path("artifacts/full_study/misspec_experiment/kuai_full_p1_results")

METHODS = {
    "opc": "opc",
    "nll": "nll",
    "hybrid_seq_f0.5": "hybrid",
    "causecap_c_r000": "cause",
    "blob_l10_nq": "blob",
    "nll_dr": "nll_dr",
}


def load_tag(tag: str) -> pd.DataFrame:
    run = ROOT / f"run_{tag}"
    rows = []
    for sm in sorted(run.glob("dataset=*/summary_metrics.csv")):
        df = pd.read_csv(sm)
        seed = int(str(sm.parent.name).split("seed=")[1].split("__")[0])
        gamma = float(tag.rsplit("_g", 1)[-1])
        dataset = "kuairand" if "kuairand" in tag else "kuairec"
        for method, g in df.groupby("method", sort=False):
            if method not in METHODS:
                continue
            r = g.iloc[-1]
            rows.append(
                dict(
                    tag=tag,
                    dataset=dataset,
                    method=METHODS[str(method)],
                    raw_method=str(method),
                    seed=seed,
                    gamma=gamma,
                    greedy=float(r["policy_rewards_greedy"]),
                )
            )
    return pd.DataFrame(rows)


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x)) if n else float("nan")
    if n >= 2:
        se = float(np.std(x, ddof=1) / np.sqrt(n))
        tcrit = float(stats.t.ppf(0.975, n - 1))
        return mean, mean - tcrit * se, mean + tcrit * se, n, int((x > 0).sum())
    return mean, float("nan"), float("nan"), n, int((x > 0).sum()) if n else 0


def fmt(m, lo, hi, n=None, signs=None):
    s = f"{m:+.2f} [{lo:+.2f},{hi:+.2f}]"
    if signs is not None and n is not None:
        s += f" ({signs}/{n})"
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tags = [
        f"nlres_p1_{ds}_full_rstar_g{g}"
        for ds in ["kuairand", "kuairec"]
        for g in ["0", "0.5"]
    ]
    df = pd.concat([load_tag(t) for t in tags], ignore_index=True)
    df["ctr_pct"] = 100.0 * df["greedy"]
    df.to_csv(OUT / "arm_values.csv", index=False)

    report = []
    report.append("Kuai FULL-catalog Phase-1 (BPR/embeddings, CPU)")
    report.append("Exact-greedy CTR %; DiD = D(0.5)-D(0); n=20 seeds 310-329")
    report.append("Methods: OPC, NLL, hybrid_seq_f0.5, CausE-cap(c), BLOB-L10-nq")
    report.append("Finished Asia/Jerusalem 2026-11-05 07:17")
    report.append("")

    summaries = {}
    pairs = [
        ("opc", "nll", "OPC-NLL"),
        ("hybrid", "nll", "H-NLL"),
        ("opc", "hybrid", "OPC-H"),
        ("cause", "nll", "CausE-NLL"),
        ("blob", "nll", "BLOB-NLL"),
        ("opc", "cause", "OPC-CausE"),
        ("opc", "blob", "OPC-BLOB"),
        ("hybrid", "cause", "H-CausE"),
        ("hybrid", "blob", "H-BLOB"),
        ("cause", "blob", "CausE-BLOB"),
    ]

    for ds in ["kuairand", "kuairec"]:
        report.append("=" * 64)
        report.append(f"DATASET: {ds}")
        report.append("=" * 64)
        sub = df[df.dataset == ds]
        report.append("")
        report.append("Absolute greedy CTR % (mean over seeds):")
        report.append(f"{'method':<10} {'g=0':>8} {'g=0.5':>8} {'d_level':>8}")
        level = {}
        for m in ["opc", "nll", "hybrid", "cause", "blob", "nll_dr"]:
            row = {}
            for g in [0.0, 0.5]:
                vals = sub[(sub.method == m) & (sub.gamma == g)]["ctr_pct"]
                row[g] = float(vals.mean()) if len(vals) else float("nan")
            level[m] = row
            if np.isnan(row[0.0]):
                continue
            report.append(
                f"{m:<10} {row[0.0]:8.2f} {row[0.5]:8.2f} {row[0.5] - row[0.0]:+8.2f}"
            )

        report.append("")
        report.append("DiDs (CTR points): D(g)=V(A)-V(B); DiD=D(0.5)-D(0)")
        ds_sum = {"levels": {k: {str(gk): gv for gk, gv in v.items()} for k, v in level.items()}, "dids": {}}
        for a, b, label in pairs:
            wa = sub[sub.method == a].set_index(["seed", "gamma"])["greedy"]
            wb = sub[sub.method == b].set_index(["seed", "gamma"])["greedy"]
            try:
                common0 = set(wa.xs(0.0, level=1).index) & set(wb.xs(0.0, level=1).index)
                common5 = set(wa.xs(0.5, level=1).index) & set(wb.xs(0.5, level=1).index)
            except KeyError:
                report.append(f"  {label}: missing gamma")
                continue
            common = sorted(common0 & common5)
            if not common:
                report.append(f"  {label}: missing")
                continue
            D0 = 100.0 * np.array([wa.loc[(s, 0.0)] - wb.loc[(s, 0.0)] for s in common])
            D5 = 100.0 * np.array([wa.loc[(s, 0.5)] - wb.loc[(s, 0.5)] for s in common])
            did = D5 - D0
            m0, lo0, hi0, n0, s0 = mean_ci(D0)
            m5, lo5, hi5, n5, s5 = mean_ci(D5)
            md, lod, hid, nd, sd = mean_ci(did)
            report.append(f"  {label}:")
            report.append(f"    D(0)   = {fmt(m0, lo0, hi0, n0, s0)}")
            report.append(f"    D(0.5) = {fmt(m5, lo5, hi5, n5, s5)}")
            report.append(f"    DiD    = {fmt(md, lod, hid, nd, sd)}")
            ds_sum["dids"][label] = {
                "D0": {"mean": m0, "ci": [lo0, hi0], "n": n0, "signs": s0},
                "D05": {"mean": m5, "ci": [lo5, hi5], "n": n5, "signs": s5},
                "DiD": {"mean": md, "ci": [lod, hid], "n": nd, "signs": sd},
            }
        summaries[ds] = ds_sum
        report.append("")

    report.append("=" * 64)
    report.append("HEADLINE DiDs (pt)")
    report.append("=" * 64)
    for ds in ["kuairand", "kuairec"]:
        d = summaries[ds]["dids"]
        report.append(f"{ds}:")
        for lab in ["OPC-NLL", "H-NLL", "OPC-CausE", "OPC-BLOB", "CausE-NLL", "BLOB-NLL"]:
            x = d[lab]["DiD"]
            report.append(
                f"  {lab:<12} {x['mean']:+.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}] "
                f"({x['signs']}/{x['n']})"
            )

    text = "\n".join(report) + "\n"
    (OUT / "report.txt").write_text(text)
    (OUT / "summary.json").write_text(json.dumps(summaries, indent=2, default=float))
    print(text)
    print(f"Wrote {OUT}/report.txt")


if __name__ == "__main__":
    main()
