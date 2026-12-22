#!/usr/bin/env python3
"""Phase 1 report: gains, restoration vs trial ceiling / class oracle, winners, seed variance."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FS = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

BIAS_LABEL = {
    "w-high.g-none.v-none": "warp-high",
    "w-none.g-high.v-none": "group-high",
    "w-none.g-none.v-high": "vector-high",
    "high": "combined-high",
}
BIAS_ORDER = ["warp-high", "group-high", "vector-high", "combined-high"]
COLORS = {"OPC": "#1f77b4", "CausE-C": "#d62728", "CausE-T": "#ff7f0e", "BLOB": "#2ca02c"}
ARM_ORACLE = {"OPC": "affine_bilinear", "CausE-C": "affine_bilinear", "CausE-T": "affine_bilinear", "BLOB": "blob"}

# (method_key, arm_label, trials_filename, greedy_column)
SLICE_SPECS = {
    "S1 linear": {
        "run": "run_phase1_v2emb_s1_linear",
        "arms": [
            ("opc", "OPC", "opc_trials.csv", "actual_reward_greedy"),
            ("causecap_c_r000", "CausE-C", "causecap_c_r000_trials.csv", "c_value_greedy"),
            ("causecap_t_r000", "CausE-T", "causecap_t_r000_trials.csv", "t_value_greedy"),
            ("blob_l10_nq", "BLOB", "blob_l10_nq_trials.csv", "value_greedy"),
        ],
        "primary": ["OPC", "CausE-C", "BLOB"],
    },
    "S2 free": {
        "run": "run_phase1_v2emb_s2_free",
        "arms": [
            ("opc", "OPC", "opc_trials.csv", "actual_reward_greedy"),
            ("causewarm_c_r000", "CausE-C", "causewarm_c_r000_trials.csv", "c_value_greedy"),
            ("causewarm_t_r000", "CausE-T", "causewarm_t_r000_trials.csv", "t_value_greedy"),
        ],
        "primary": ["OPC", "CausE-C"],
    },
    "S3 mlp64": {
        "run": "run_phase1_v2emb_s3_mlp64",
        "arms": [
            ("opc", "OPC", "opc_trials.csv", "actual_reward_greedy"),
            ("causecap_c_r000", "CausE-C", "causecap_c_r000_trials.csv", "c_value_greedy"),
            ("causecap_t_r000", "CausE-T", "causecap_t_r000_trials.csv", "t_value_greedy"),
        ],
        "primary": ["OPC", "CausE-C"],
    },
}
SEEDS = (100, 101, 102)
ORACLE_DIR = FS / "phase1_v2emb_class_oracles"


def load_oracles() -> pd.DataFrame:
    # Prefer per-world CSV from the v2-emb rebuild; fall back to split blob_controlled files.
    combined = ORACLE_DIR / "class_oracles.csv"
    if combined.exists():
        o = pd.read_csv(combined)
        o = o[(o["objective"] == "value") & (o["class"].isin(["affine_bilinear", "blob"]))].copy()
        return o[["dataset", "bias", "seed", "class", "greedy"]].rename(
            columns={"greedy": "class_oracle_greedy", "class": "oracle_class"})
    frames = []
    for ds in ("ml", "anime"):
        path = FS / "blob_controlled_25k" / "class_oracles" / f"class_oracles_{ds}.csv"
        o = pd.read_csv(path)
        o = o[(o["objective"] == "value") & (o["class"].isin(["affine_bilinear", "blob"]))].copy()
        o["dataset"] = ds
        frames.append(o[["dataset", "bias", "seed", "class", "greedy"]].rename(
            columns={"greedy": "class_oracle_greedy", "class": "oracle_class"}))
    return pd.concat(frames, ignore_index=True)


def parse_cell_dir(name: str) -> dict:
    parts = dict(x.split("=", 1) for x in name.split("__") if "=" in x)
    return {"dataset": parts["dataset"], "bias": parts["bias"], "seed": int(parts["seed"])}


def load_slice(slice_name: str, n: int = 100_000, seeds=SEEDS) -> pd.DataFrame:
    spec = SLICE_SPECS[slice_name]
    root = FS / spec["run"]
    summary = pd.read_csv(root / "all_summary_metrics.csv")
    summary = summary[summary["seed"].isin(seeds)].copy()
    rows = []
    for method, arm, trial_file, gcol in spec["arms"]:
        if method == "opc":
            sub = summary[(summary["method"] == "opc") & (summary["train_size"] == n)]
        else:
            sub = summary[summary["method"] == method]
            if "n_control" in sub.columns and sub["n_control"].notna().any():
                sub = sub[sub["n_control"] == float(n)]
        for _, r in sub.iterrows():
            rows.append({
                "slice": slice_name, "arm": arm, "method": method,
                "dataset": r["dataset"], "seed": int(r["seed"]), "bias": r["noise_level"],
                "greedy": float(r["policy_rewards_greedy"]),
                "logger": float(r["logger_greedy_ctr"]),
            })
    t = pd.DataFrame(rows)

    # best-of-20 from trial CSVs
    trial_rows = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not d.name.startswith("dataset="):
            continue
        cell = parse_cell_dir(d.name)
        if cell["seed"] not in seeds:
            continue
        for method, arm, trial_file, gcol in spec["arms"]:
            p = d / trial_file
            if not p.exists():
                continue
            tr = pd.read_csv(p)
            if gcol not in tr.columns:
                raise SystemExit(f"missing {gcol} in {p}")
            # OPC trials file may mix sizes; prefer matching train_size when present
            if "train_size" in tr.columns:
                tr_n = tr[tr["train_size"] == n]
                if len(tr_n):
                    tr = tr_n
            trial_rows.append({**cell, "arm": arm, "best_trial": float(tr[gcol].max())})
    trials = pd.DataFrame(trial_rows)
    t = t.merge(trials, on=["dataset", "bias", "seed", "arm"], how="left")
    if t["best_trial"].isna().any():
        miss = t[t["best_trial"].isna()][["slice", "dataset", "bias", "seed", "arm"]]
        raise SystemExit(f"missing best_trial:\n{miss}")

    oracles = load_oracles()
    t["oracle_class"] = t["arm"].map(ARM_ORACLE)
    t = t.merge(oracles, on=["dataset", "bias", "seed", "oracle_class"], how="left")

    t["gain"] = t["greedy"] - t["logger"]
    t["gain_pts"] = 100 * t["gain"]
    t["trial_gap"] = t["best_trial"] - t["logger"]
    t["restored_trial"] = np.where(t["trial_gap"] > 1e-4, t["gain"] / t["trial_gap"], np.nan)
    t["restored_trial_pct"] = 100 * t["restored_trial"]
    t["class_gap"] = t["class_oracle_greedy"] - t["logger"]
    t["restored_class"] = np.where(t["class_gap"] > 5e-3, t["gain"] / t["class_gap"], np.nan)
    t["restored_class_pct"] = 100 * t["restored_class"]
    t["class_gap_ok"] = t["class_gap"] > 5e-3
    t["bias_label"] = t["bias"].map(BIAS_LABEL).fillna(t["bias"])
    t["bias_label"] = pd.Categorical(t["bias_label"], categories=BIAS_ORDER, ordered=True)
    return t.sort_values(["dataset", "bias_label", "seed", "arm"]).reset_index(drop=True)


def mean_std(s: pd.Series) -> tuple[float, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return float("nan"), float("nan")
    if len(s) == 1:
        return float(s.iloc[0]), float("nan")
    return float(s.mean()), float(s.std(ddof=1))


def summarize(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sl, ds, bias, arm), g in t.groupby(["slice", "dataset", "bias_label", "arm"], observed=True):
        mg, sg = mean_std(g["gain_pts"])
        mr, sr = mean_std(g["restored_trial_pct"])
        mc, sc = mean_std(g["restored_class_pct"])
        rows.append({
            "slice": sl, "dataset": ds, "bias": str(bias), "arm": arm, "n_seeds": len(g),
            "gain_pts_mean": mg, "gain_pts_std": sg,
            "restored_trial_pct_mean": mr, "restored_trial_pct_std": sr,
            "restored_class_pct_mean": mc, "restored_class_pct_std": sc,
            "class_gap_ok_n": int(g["class_gap_ok"].sum()),
            "logger_mean": float(g["logger"].mean()),
            "greedy_mean": float(g["greedy"].mean()),
            "best_trial_mean": float(g["best_trial"].mean()),
            "class_oracle_mean": float(g["class_oracle_greedy"].mean()) if g["class_oracle_greedy"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def winners(t: pd.DataFrame, primary: list[str]) -> pd.DataFrame:
    sub = t[t["arm"].isin(primary)]
    rows = []
    for (sl, ds, bias, seed), g in sub.groupby(["slice", "dataset", "bias_label", "seed"], observed=True):
        if g["gain_pts"].isna().all():
            continue
        best = g.loc[g["gain_pts"].idxmax()]
        row = {
            "slice": sl, "dataset": ds, "bias": str(bias), "seed": int(seed),
            "winner": best["arm"], "best_gain_pts": float(best["gain_pts"]),
            "best_restored_trial_pct": float(best["restored_trial_pct"]),
        }
        for a in primary:
            ga = g[g.arm == a]
            if len(ga):
                row[f"gain_{a}"] = float(ga["gain_pts"].iloc[0])
                row[f"restored_trial_{a}"] = float(ga["restored_trial_pct"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(mean, std, digits=1):
    if np.isnan(mean):
        return "—"
    if np.isnan(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def plot_grouped(t: pd.DataFrame, path: Path, title: str, arms: list[str], col: str, ylabel: str,
                 hline=None):
    datasets = sorted(t["dataset"].unique())
    biases = [b for b in BIAS_ORDER if b in set(map(str, t["bias_label"].unique()))]
    fig, axes = plt.subplots(len(datasets), max(len(biases), 1),
                             figsize=(3.4 * max(len(biases), 1), 3.1 * len(datasets)),
                             sharey=True, squeeze=False)
    x = np.arange(len(arms))
    for i, ds in enumerate(datasets):
        for j, bias in enumerate(biases):
            ax = axes[i][j]
            g = t[(t.dataset == ds) & (t.bias_label.astype(str) == bias)]
            means, stds, raw = [], [], []
            for arm in arms:
                s = g.loc[g.arm == arm, col]
                m, sd = mean_std(s)
                means.append(m)
                stds.append(0.0 if np.isnan(sd) else sd)
                raw.append(s.dropna().values)
            ax.bar(x, means, yerr=stds, capsize=3, color=[COLORS.get(a, "#888") for a in arms],
                   alpha=0.88, error_kw={"elinewidth": 1})
            for k, vals in enumerate(raw):
                ax.scatter(np.full(len(vals), x[k]), vals, color="k", s=20, zorder=3)
            ax.axhline(0, color="k", lw=0.5)
            if hline is not None:
                ax.axhline(hline, color="gray", ls="--", lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(arms, rotation=25, ha="right", fontsize=8)
            ax.set_title(f"{ds} · {bias}", fontsize=10)
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_report(all_t: pd.DataFrame, summary: pd.DataFrame, win: pd.DataFrame) -> str:
    lines = []
    lines.append("Phase 1 results (BPR v2 embeddings)")
    lines.append("n=100k, seeds 100–102. Logger = world logger_greedy_ctr.")
    lines.append("Gain = selected greedy - logger (CTR points).")
    lines.append("Restored (trial) = gain / (best-of-20-trials - logger): share of what the search found.")
    lines.append("Restored (class) = gain / (class_oracle - logger) only if class gap > 0.5 CTR pt;")
    lines.append("  class oracles from phase1_v2emb_class_oracles (same embeddings/worlds).")
    lines.append("± is sample std across the three seeds.")
    lines.append("")

    for sl, spec in SLICE_SPECS.items():
        arms = [a for _, a, _, _ in spec["arms"]]
        primary = spec["primary"]
        s = summary[summary["slice"] == sl]
        w = win[win["slice"] == sl]
        lines.append("=" * 78)
        lines.append(f"SLICE {sl}   primary arms: {', '.join(primary)}")
        lines.append("=" * 78)

        lines.append("\n--- Greedy gain over logger (CTR points) ---")
        hdr = f"{'dataset':8} {'bias':14} " + " ".join(f"{a:>14}" for a in arms)
        lines.append(hdr)
        for (ds, bias), g in s.groupby(["dataset", "bias"], sort=False):
            cells = []
            for a in arms:
                r = g[g.arm == a]
                cells.append(f"{fmt(r.gain_pts_mean.iloc[0], r.gain_pts_std.iloc[0]) if len(r) else '—':>14}")
            lines.append(f"{ds:8} {bias:14} " + " ".join(cells))

        lines.append("\n--- % restored of best-of-20 trial ceiling ---")
        lines.append(hdr)
        for (ds, bias), g in s.groupby(["dataset", "bias"], sort=False):
            cells = []
            for a in arms:
                r = g[g.arm == a]
                cells.append(
                    f"{fmt(r.restored_trial_pct_mean.iloc[0], r.restored_trial_pct_std.iloc[0]) if len(r) else '—':>14}")
            lines.append(f"{ds:8} {bias:14} " + " ".join(cells))

        lines.append("\n--- % restored of class-oracle gap (n/a if gap ≤ 0.5 pt) ---")
        lines.append(hdr)
        for (ds, bias), g in s.groupby(["dataset", "bias"], sort=False):
            cells = []
            for a in arms:
                r = g[g.arm == a]
                if not len(r) or r.class_gap_ok_n.iloc[0] == 0:
                    cells.append(f"{'n/a':>14}")
                elif r.class_gap_ok_n.iloc[0] < r.n_seeds.iloc[0]:
                    cells.append(f"{fmt(r.restored_class_pct_mean.iloc[0], r.restored_class_pct_std.iloc[0]) + '*':>14}")
                else:
                    cells.append(
                        f"{fmt(r.restored_class_pct_mean.iloc[0], r.restored_class_pct_std.iloc[0]):>14}")
            lines.append(f"{ds:8} {bias:14} " + " ".join(cells))

        lines.append("\n--- Who did best where (highest greedy gain) ---")
        for (ds, bias), g in w.groupby(["dataset", "bias"], sort=False):
            counts = g["winner"].value_counts()
            tally = " ".join(f"{k}×{v}" for k, v in counts.items())
            detail = ", ".join(
                f"s{int(r.seed)}:{r.winner} ({r.best_gain_pts:+.2f}pt)" for _, r in g.sort_values("seed").iterrows())
            lines.append(f"  {ds:6} {bias:14}  {tally}  |  {detail}")

        lines.append("\n--- Seed variance (std of gain_pts across seeds; primary arms) ---")
        for a in primary:
            sa = s[s.arm == a]
            stds = sa["gain_pts_std"].dropna()
            gains = all_t[(all_t.slice == sl) & (all_t.arm == a)]["gain_pts"]
            lines.append(
                f"  {a:10}  per-cell std: median {stds.median():.2f} pt "
                f"(range {stds.min():.2f}–{stds.max():.2f}); "
                f"pooled std across worlds {gains.std(ddof=1):.2f} pt"
            )

        # paired OPC - CausE-C
        c = all_t[(all_t.slice == sl) & (all_t.arm.isin(["OPC", "CausE-C"]))]
        wide = c.pivot_table(index=["dataset", "bias_label", "seed"], columns="arm",
                             values="gain_pts", observed=True)
        if "OPC" in wide.columns and "CausE-C" in wide.columns:
            wide = wide.copy()
            wide["diff"] = wide["OPC"] - wide["CausE-C"]
            lines.append("\n--- Paired OPC − CausE-C (gain pts; + ⇒ OPC better) ---")
            for (ds, bias), g in wide.groupby(["dataset", "bias_label"], observed=True):
                m, sd = mean_std(g["diff"])
                per = ", ".join(f"{v:+.2f}" for v in g["diff"].values)
                lines.append(f"  {ds:6} {str(bias):14}  {fmt(m, sd)}   [{per}]")
        lines.append("")

    # overview winners
    lines.append("=" * 78)
    lines.append("OVERVIEW")
    lines.append("=" * 78)
    for sl, spec in SLICE_SPECS.items():
        w = win[win["slice"] == sl]
        lines.append(f"{sl}: " + ", ".join(f"{k} wins {v}/{len(w)}" for k, v in w["winner"].value_counts().items()))
    text = "\n".join(lines) + "\n"
    (OUT / "table.txt").write_text(text)
    return text


def main():
    frames = [load_slice(sl) for sl in SLICE_SPECS]
    # tag slice already inside
    all_t = pd.concat(frames, ignore_index=True)
    summary = summarize(all_t)
    win = pd.concat([
        winners(all_t[all_t.slice == sl], spec["primary"]) for sl, spec in SLICE_SPECS.items()
    ], ignore_index=True)

    all_t.to_csv(OUT / "table_conditions.csv", index=False, float_format="%.6g")
    summary.to_csv(OUT / "table_summary.csv", index=False, float_format="%.6g")
    win.to_csv(OUT / "table_winners.csv", index=False, float_format="%.6g")

    text = write_report(all_t, summary, win)

    for sl, spec in SLICE_SPECS.items():
        tag = sl.split()[0].lower()
        arms = spec["primary"]
        sub = all_t[all_t.slice == sl]
        plot_grouped(sub, OUT / f"fig_{tag}_gain.png",
                     f"{sl} — greedy gain over logger", arms, "gain_pts",
                     "greedy − logger (CTR pts)")
        plot_grouped(sub, OUT / f"fig_{tag}_restored_trial.png",
                     f"{sl} — % of best-of-20 trial gap restored", arms, "restored_trial_pct",
                     "% of trial ceiling restored", hline=100)
        # class oracle where available
        sub_c = sub[sub.class_gap_ok].copy()
        if len(sub_c):
            plot_grouped(sub_c, OUT / f"fig_{tag}_restored_class.png",
                         f"{sl} — % of class-oracle gap restored (valid gaps only)",
                         arms, "restored_class_pct", "% of class-oracle gap", hline=100)

    # overview figure
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    for ax, (sl, spec) in zip(axes, SLICE_SPECS.items()):
        arms = spec["primary"]
        g = all_t[(all_t.slice == sl) & (all_t.arm.isin(arms))]
        means, stds = [], []
        for arm in arms:
            s = g.loc[g.arm == arm, "gain_pts"]
            means.append(s.mean())
            stds.append(s.std(ddof=1))
        x = np.arange(len(arms))
        ax.bar(x, means, yerr=stds, capsize=4, color=[COLORS[a] for a in arms], alpha=0.88)
        for k, arm in enumerate(arms):
            vals = g.loc[g.arm == arm, "gain_pts"].values
            ax.scatter(np.full(len(vals), x[k]), vals, color="k", s=16, zorder=3, alpha=0.75)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(arms)
        ax.set_title(sl)
        if ax is axes[0]:
            ax.set_ylabel("greedy − logger (CTR pts)")
    fig.suptitle("Phase 1 overview — gain over logger (points = worlds; bar = mean±std)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_overview_gain.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(text)
    print(f"Wrote report under {OUT}")


if __name__ == "__main__":
    main()
