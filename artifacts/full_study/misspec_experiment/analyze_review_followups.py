#!/usr/bin/env python3
"""Summarize bias=none SoftAND, SoftAND MLP extend, DM ablation, class oracles."""
from __future__ import annotations
import math, statistics, json
from collections import defaultdict
from pathlib import Path
import pandas as pd

STUDY = Path("artifacts/full_study")
OUT = Path("artifacts/full_study/misspec_experiment/review_followup_results.md")
ORACLE_ROOT = Path("artifacts/full_study/misspec_experiment/softand_class_oracles")


def tcrit(n):
    return {5: 2.776, 10: 2.262, 20: 2.093}.get(n, 1.96 + 2.4 / max(n - 1, 1))


def mean_ci(xs):
    xs = [x for x in xs if x == x]
    n = len(xs)
    if not n:
        return float("nan"), float("nan"), float("nan"), 0
    m = statistics.fmean(xs)
    if n == 1:
        return m, float("nan"), float("nan"), 1
    h = tcrit(n) * statistics.stdev(xs) / math.sqrt(n)
    return m, m - h, m + h, n


def pct(v):
    return v * 100 if abs(v) <= 1.5 else v


def load(tag):
    root = STUDY / f"run_{tag}"
    if not root.exists():
        return pd.DataFrame()
    rows = []
    for f in root.rglob("runs_long.csv"):
        seed = None
        for part in f.parts:
            for tok in part.split("__"):
                if tok.startswith("seed="):
                    try:
                        seed = int(tok.split("=", 1)[1])
                    except Exception:
                        pass
        df = pd.read_csv(f)
        if "is_winning_run" in df.columns:
            w = df[df.is_winning_run.astype(str).str.lower().isin(["1", "true"])]
            if len(w):
                df = w
        df = df.copy()
        df["seed"] = seed
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def ladder_table(tag, methods=("opc", "nll", "hybrid_seq_f0.5", "dm")):
    df = load(tag)
    if df.empty:
        return f"_missing `{tag}`_\n"
    lines = [f"### `{tag}`", "", "| N | " + " | ".join(methods) + " | D(OPC−NLL) | clear |", "|---:" + " |---:" * (len(methods) + 2) + "|"]
    for n in sorted(df.train_size.unique()):
        if int(n) <= 0:
            continue
        sub = df[df.train_size == n]
        by = defaultdict(dict)
        for _, r in sub.iterrows():
            by[r.seed][r.method] = r
        cells = []
        for m in methods:
            vs = [pct(float(md[m].policy_rewards_greedy)) for md in by.values() if m in md]
            mm, lo, hi, nn = mean_ci(vs)
            cells.append(f"{mm:.2f}" if nn else "—")
        Ds = []
        for md in by.values():
            if "opc" in md and "nll" in md:
                Ds.append(pct(float(md["opc"].policy_rewards_greedy)) - pct(float(md["nll"].policy_rewards_greedy)))
        mD, lo, hi, nn = mean_ci(Ds)
        clear = "—" if nn < 2 else ("OPC" if lo > 0 else ("NLL" if hi < 0 else "unclear"))
        dcell = f"{mD:+.2f} [{lo:+.2f},{hi:+.2f}]" if nn >= 2 else "—"
        lines.append(f"| {int(n)} | " + " | ".join(cells) + f" | {dcell} | {clear} |")
    lines.append("")
    return "\n".join(lines)


def oracle_section():
    if not ORACLE_ROOT.exists():
        return "_oracles not ready_\n"
    parts = ["## Class oracles (affine-bilinear)", ""]
    for p in sorted(ORACLE_ROOT.glob("*/class_oracles.csv")):
        df = pd.read_csv(p)
        parts.append(f"### `{p.parent.name}`")
        for _, r in df.iterrows():
            parts.append(
                f"- seed={r.get('seed')} {r['class']}/{r['objective']}: greedy={100*float(r['greedy']):.2f}%"
            )
        parts.append("")
    return "\n".join(parts)


def main():
    blocks = [
        "# Review follow-up results",
        "",
        "## SoftAND bias=none (clean features)",
        "",
        ladder_table("scale_sm_softand_g0_biasnone"),
        ladder_table("scale_sm_softand_g0.5_biasnone"),
        ladder_table("scale_sm_softand_g2_biasnone"),
        "## SoftAND γ=2 MLP extend",
        "",
        ladder_table("scale_sm_softand_g2_mlp64"),
        ladder_table("scale_sm_softand_g2_mlp256"),
        "## SoftAND bias=high + DM",
        "",
        ladder_table("scale_sm_softand_g0"),
        ladder_table("scale_sm_softand_g2"),
        oracle_section(),
    ]
    OUT.write_text("\n".join(blocks))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
