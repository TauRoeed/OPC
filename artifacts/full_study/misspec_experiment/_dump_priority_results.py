#!/usr/bin/env python3
"""Dump P1–P4 + infinity summary tables for thumb-rule refresh."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

STUDY = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent

TAGS = {
    "P1 SoftAND confirm γ=0.5": "scale_p5_softand_g0.5",
    "P1 SoftAND confirm γ=2": "scale_p5_softand_g2",
    "P2 group50 γ=0": "scale_geom_st15_group50_g0",
    "P2 group50 γ=2": "scale_geom_st15_group50_g2",
    "P2 vector50 γ=0": "scale_geom_st15_vector50_g0",
    "P2 vector50 γ=2": "scale_geom_st15_vector50_g2",
    "P3 all50": "scale_bias_st15_g0.5_all50",
    "P3 warp85": "scale_bias_st15_g0.5_warp85",
    "P3 group85": "scale_bias_st15_g0.5_group85",
    "P3 vector85": "scale_bias_st15_g0.5_vector85",
    "P4 SoftAND hyb γ=0": "scale_sm_softand_hyb_g0",
    "P4 SoftAND hyb γ=0.5": "scale_sm_softand_hyb_g0.5",
    "P4 SoftAND hyb γ=2": "scale_sm_softand_hyb_g2",
    "Inf SoftAND γ=0.5": "scale_inf_softand_g0.5",
    "Inf SoftAND γ=2": "scale_inf_softand_g2",
    "Inf SoftThresh γ=0.5": "scale_inf_st15_g0.5",
    "Inf SoftThresh γ=2": "scale_inf_st15_g2",
}

HYB = ["hybrid_seq_f0.25", "hybrid_seq_f0.5", "hybrid_seq_f0.75", "hybrid_seq_adapt"]


def tcrit(n: int) -> float:
    table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 20: 2.093}
    if n in table:
        return table[n]
    return 1.96 + 2.4 / max(n - 1, 1)


def mean_ci(xs):
    xs = [x for x in xs if x == x]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    m = statistics.fmean(xs)
    if n == 1:
        return m, float("nan"), float("nan"), 1
    s = statistics.stdev(xs)
    h = tcrit(n) * s / math.sqrt(n)
    return m, m - h, m + h, n


def load_tag(tag: str) -> pd.DataFrame:
    root = STUDY / f"run_{tag}"
    rows = []
    for f in root.rglob("runs_long.csv"):
        seed = None
        for part in f.parts:
            for tok in part.split("__"):
                if tok.startswith("seed="):
                    try:
                        seed = int(tok.split("=", 1)[1])
                    except ValueError:
                        pass
        df = pd.read_csv(f)
        if "is_winning_run" in df.columns:
            w = df[df["is_winning_run"].astype(str).str.lower().isin(["1", "true"])]
            if len(w):
                df = w
        df = df.copy()
        df["seed"] = seed
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def to_pct(v):
    if v != v:
        return v
    return v * 100.0 if abs(v) <= 1.5 else v


def summarize_methods(df: pd.DataFrame) -> list[str]:
    lines = []
    if df.empty:
        return ["(no data)"]
    methods = sorted(df["method"].dropna().unique())
    sizes = sorted(df["train_size"].dropna().unique())
    # header
    cols = ["N", "n"]
    for m in methods:
        cols.append(f"V_{m}")
    cols += ["D=OPC−NLL [CI]", "clear", "ρ_OPC", "ρ_NLL"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---:"] * len(cols)) + "|")
    for n in sizes:
        sub = df[df.train_size == n]
        # per seed best per method
        by_seed = defaultdict(dict)
        for _, r in sub.iterrows():
            by_seed[r["seed"]][r["method"]] = r
        Vs = {m: [] for m in methods}
        Ds, rhos_o, rhos_n = [], [], []
        for seed, md in by_seed.items():
            for m in methods:
                if m in md:
                    Vs[m].append(to_pct(float(md[m]["policy_rewards_greedy"])))
            if "opc" in md and "nll" in md:
                vo = to_pct(float(md["opc"]["policy_rewards_greedy"]))
                vn = to_pct(float(md["nll"]["policy_rewards_greedy"]))
                Ds.append(vo - vn)
                eo = float(md["opc"].get("weights_ess", float("nan")))
                en = float(md["nll"].get("weights_ess", float("nan")))
                rhos_o.append(eo / n if eo == eo else float("nan"))
                rhos_n.append(en / n if en == en else float("nan"))
        mD, lo, hi, ns = mean_ci(Ds)
        clear = "OPC" if lo == lo and lo > 0 else ("NLL" if hi == hi and hi < 0 else "—")
        cells = [str(int(n)), str(ns)]
        for m in methods:
            mm, _, _, _ = mean_ci(Vs[m])
            cells.append(f"{mm:.2f}" if mm == mm else "—")
        cells.append(f"{mD:+.2f} [{lo:+.2f}, {hi:+.2f}]" if mD == mD else "—")
        cells.append(f"**{clear}**")
        ro, _, _, _ = mean_ci(rhos_o)
        rn, _, _, _ = mean_ci(rhos_n)
        cells.append(f"{ro*100:.2f}%" if ro == ro else "—")
        cells.append(f"{rn*100:.2f}%" if rn == rn else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main():
    lines = [
        "# Priority 1–4 + Infinity results dump",
        "",
        f"Generated for thumb-rule refresh. Primary = greedy CTR %.",
        "",
    ]
    for title, tag in TAGS.items():
        lines.append(f"## {title} (`{tag}`)")
        lines.append("")
        df = load_tag(tag)
        lines.extend(summarize_methods(df))
        lines.append("")
    out = OUT / "PRIORITY_RESULTS_DUMP.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")
    # also print infinity + softand p5 briefly
    for title in ["P1 SoftAND confirm γ=2", "P1 SoftAND confirm γ=0.5", "Inf SoftAND γ=2", "Inf SoftAND γ=0.5", "Inf SoftThresh γ=2", "Inf SoftThresh γ=0.5"]:
        print("\n###", title)
        print("\n".join(summarize_methods(load_tag(TAGS[title]))))


if __name__ == "__main__":
    main()
