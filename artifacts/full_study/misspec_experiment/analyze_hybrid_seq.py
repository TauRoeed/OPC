"""Confirmatory H-seq report: V(H) vs NLL / OPC / nll_dr by gamma."""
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
    gamma = float(tag.rsplit("_g", 1)[-1])
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        df = pd.read_csv(sm)
        seed = int(str(sm.parent.name).split("seed=")[1].split("__")[0])
        for method, g in df.groupby("method", sort=False):
            r = g.iloc[-1]
            if int(r.get("train_size", 0) or 0) <= 0:
                continue
            rows.append(dict(tag=tag, method=str(method), seed=seed, gamma=gamma,
                             greedy=float(r["policy_rewards_greedy"])))
    return pd.DataFrame(rows)


def _delta_stats(piv: pd.DataFrame, a: str, b: str) -> dict:
    if a not in piv.columns or b not in piv.columns:
        return {}
    d = 100.0 * (piv[a] - piv[b])
    n = int(d.notna().sum())
    mean = float(d.mean()) if n else float("nan")
    if n >= 2:
        se = float(d.std(ddof=1) / np.sqrt(n))
        t = float(stats.t.ppf(0.975, n - 1))
        lo, hi = mean - t * se, mean + t * se
    else:
        se = lo = hi = float("nan")
    return dict(mean=mean, se=se, ci95=[lo, hi], signs=int((d > 0).sum()), n=n,
                per_seed=d.dropna().to_dict())


def _block(df: pd.DataFrame, hybrid: str, label: str) -> tuple[str, dict]:
    lines = [f"### {label} ###", f"hybrid={hybrid}"]
    summary = {"label": label, "hybrid": hybrid, "by_gamma": {}}
    for gamma in sorted(df.gamma.unique()):
        sub = df[df.gamma == gamma]
        piv = sub.pivot_table(index="seed", columns="method", values="greedy")
        means = {m: float(100.0 * piv[m].mean()) for m in piv.columns}
        lines.append(f"gamma={gamma:g} mean greedy CTR pt: " +
                     ", ".join(f"{m}={means[m]:.2f}" for m in sorted(means)))
        block = {"means_pt": means}
        for base in ("nll", "opc", "nll_dr"):
            st = _delta_stats(piv, hybrid, base)
            if st:
                block[f"vs_{base}"] = st
                lines.append(
                    f"  V(H)-V({base}): {st['mean']:+.2f} pt  "
                    f"CI[{st['ci95'][0]:+.2f},{st['ci95'][1]:+.2f}]  "
                    f"signs {st['signs']}/{st['n']}"
                )
        # gates at this gamma
        vs_nll = block.get("vs_nll", {})
        vs_opc = block.get("vs_opc", {})
        vs_nd = block.get("vs_nll_dr", {})
        if gamma == 0.0 and vs_nll:
            block["g_well"] = bool(vs_nll["mean"] >= -0.5)
            lines.append(f"  G_well (>= -0.5 vs NLL)? {block['g_well']}")
        if gamma in (0.5, 100.0) and vs_nll:
            block["g_misspec"] = bool(
                vs_nll["mean"] >= 0.5 and vs_nll["ci95"][0] > 0 and vs_nll["signs"] >= 7
            )
            lines.append(f"  G_misspec? {block['g_misspec']}")
        if vs_nll and vs_opc and means:
            vmax = max(means.get("nll", -1), means.get("opc", -1))
            block["g_dominate"] = bool(means.get(hybrid, -99) >= vmax - 0.3)
            lines.append(f"  G_dominate (within 0.3 of max NLL/OPC)? {block['g_dominate']}")
        if vs_nd:
            block["g_kill"] = bool(vs_nd["mean"] >= 0.3)
            lines.append(f"  G_kill (beat nll_dr by >=0.3)? {block['g_kill']}")
        summary["by_gamma"][str(gamma)] = block
        lines.append("")
    return "\n".join(lines), summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/full_study")
    ap.add_argument("--softand-tags", nargs="+", default=[])
    ap.add_argument("--rstar-tags", nargs="+", default=[])
    ap.add_argument("--hybrid", required=True)
    ap.add_argument("--out", default="artifacts/full_study/misspec_experiment/hybrid_seq_h1")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)

    texts, payloads = [], {}
    if args.softand_tags:
        df = pd.concat([_load_tag(root, t) for t in args.softand_tags], ignore_index=True)
        df.to_csv(out / "softand_arm_values.csv", index=False)
        text, summ = _block(df, args.hybrid, "SoftAND*")
        texts.append(text)
        payloads["softand"] = summ
    if args.rstar_tags:
        df = pd.concat([_load_tag(root, t) for t in args.rstar_tags], ignore_index=True)
        df.to_csv(out / "rstar_arm_values.csv", index=False)
        text, summ = _block(df, args.hybrid, "R*")
        texts.append(text)
        payloads["rstar"] = summ

    report = "\n".join(texts) + "\n"
    (out / "hybrid_report.txt").write_text(report)
    (out / "hybrid_summary.json").write_text(json.dumps(payloads, indent=2, default=float))
    print(report)


if __name__ == "__main__":
    main()
