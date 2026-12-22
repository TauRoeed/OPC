#!/usr/bin/env python3
"""LOO-cell + seed-bootstrap analysis for dm_opc_optimism_long*.csv."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("artifacts/full_study/misspec_experiment")
MD = OUT / "dm_opc_optimism_SUMMARY.md"


def load_merged() -> list[dict]:
    paths = sorted(OUT.glob("dm_opc_optimism_long*.csv"))
    paths = [p for p in paths if "smoke" not in p.name]
    if not paths:
        raise FileNotFoundError("no dm_opc_optimism_long*.csv")
    # Prefer merged untagged if present; else concat shards
    untagged = OUT / "dm_opc_optimism_long.csv"
    if untagged.exists():
        paths = [untagged]
    rows = []
    seen = set()
    for p in paths:
        for r in csv.DictReader(p.open()):
            key = (r["cell_id"], r["seed"])
            if key in seen:
                continue
            seen.add(key)
            for k, v in list(r.items()):
                if k.startswith(("opc_", "dm_", "reg2_", "hit2_", "boot_", "point_", "gamma", "train_size", "seed")):
                    try:
                        r[k] = float(v)
                    except (TypeError, ValueError):
                        pass
            rows.append(r)
    return rows


def pick_cols(rows: list[dict]) -> list[str]:
    keys = [k[5:] for k in rows[0] if k.startswith("pick_")]
    return sorted(set(keys))


def eval_rule(rows, pick_key: str) -> dict:
    picks = [r[f"pick_{pick_key}"] for r in rows]
    hit2 = float(np.mean([p == r["oracle2"] for p, r in zip(picks, rows)]))
    reg2 = float(np.mean([r[f"reg2_{pick_key}"] for r in rows]))
    o2d = sum(r["oracle2"] == "opc" and p == "dm" for r, p in zip(rows, picks))
    d2o = sum(r["oracle2"] == "dm" and p == "opc" for r, p in zip(rows, picks))
    out = dict(hit2=hit2, reg2=reg2, o2d=o2d, d2o=d2o, n=len(rows), n_dm=sum(p == "dm" for p in picks))
    for pan in ("F", "N"):
        idx = [i for i, r in enumerate(rows) if r["panel"] == pan]
        if not idx:
            continue
        out[f"{pan}_hit2"] = float(np.mean([picks[i] == rows[i]["oracle2"] for i in idx]))
        out[f"{pan}_reg2"] = float(np.mean([rows[i][f"reg2_{pick_key}"] for i in idx]))
        out[f"{pan}_o2d"] = sum(rows[i]["oracle2"] == "opc" and picks[i] == "dm" for i in idx)
    return out


def bootstrap_ci(rows, pick_key: str, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    # stratify by cell
    by = defaultdict(list)
    for r in rows:
        by[r["cell_id"]].append(r)
    cells = list(by.keys())
    stats = []
    for _ in range(B):
        sample = []
        for c in cells:
            rs = by[c]
            idx = rng.integers(0, len(rs), len(rs))
            sample.extend(rs[i] for i in idx)
        stats.append(float(np.mean([r[f"reg2_{pick_key}"] for r in sample])))
    arr = np.asarray(stats)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def loo_tune(rows, family: str, grid: list) -> tuple[dict, list]:
    """Leave-one-cell-out: pick hyperparam minimizing train mean reg2."""
    cells = sorted(set(r["cell_id"] for r in rows))
    oos_rows = []
    oos_picks = []
    chosen = []
    for hold in cells:
        train = [r for r in rows if r["cell_id"] != hold]
        test = [r for r in rows if r["cell_id"] == hold]
        best_hp, best_reg = None, 1e9
        for hp in grid:
            key = family.format(hp=hp)
            rg = float(np.mean([r[f"reg2_{key}"] for r in train]))
            if rg < best_reg - 1e-12:
                best_reg, best_hp = rg, hp
        chosen.append((hold, best_hp))
        key = family.format(hp=best_hp)
        for r in test:
            oos_rows.append(r)
            oos_picks.append(r[f"pick_{key}"])
    # build synthetic eval using stored reg2 of chosen picks
    regs = []
    hits = []
    o2d = d2o = 0
    for r, p, (hold, hp) in zip(oos_rows, oos_picks, [(c, h) for c, h in chosen for _ in range(10)]):
        pass
    # redo cleanly
    oos_rows, regs, hits = [], [], []
    o2d = d2o = 0
    n_dm = 0
    panel = {"F": [], "N": []}
    for hold, hp in chosen:
        key = family.format(hp=hp)
        for r in rows:
            if r["cell_id"] != hold:
                continue
            p = r[f"pick_{key}"]
            oos_rows.append(r)
            regs.append(r[f"reg2_{key}"])
            hits.append(int(p == r["oracle2"]))
            o2d += int(r["oracle2"] == "opc" and p == "dm")
            d2o += int(r["oracle2"] == "dm" and p == "opc")
            n_dm += int(p == "dm")
            panel[r["panel"]].append(r[f"reg2_{key}"])
    e = dict(
        hit2=float(np.mean(hits)),
        reg2=float(np.mean(regs)),
        o2d=o2d,
        d2o=d2o,
        n=len(regs),
        n_dm=n_dm,
        F_reg2=float(np.mean(panel["F"])) if panel["F"] else float("nan"),
        N_reg2=float(np.mean(panel["N"])) if panel["N"] else float("nan"),
        hps=dict(Counter(h for _, h in chosen)),
    )
    return e, chosen


def main():
    rows = load_merged()
    # Merge shards into canonical if needed
    if not (OUT / "dm_opc_optimism_long.csv").exists() and len(rows) >= 100:
        with (OUT / "dm_opc_optimism_long.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    rules = pick_cols(rows)
    fixed = [r for r in rules if not any(x in r for x in ("opt0", "opt01", "opt025", "opt05", "opt10")) or r.startswith("hyb_opt") or r.startswith("boot") or r in ("soft", "hyb002", "boot_p10")]
    # Evaluate all fixed pick_* present
    lines = [
        "# DM–OPC optimism correction — robust results",
        "",
        f"n={len(rows)} runs. Regret = vs best of `{{opc,dm}}` (reg2). "
        "Primary protocol: LOO-cell tune + seed-stratified bootstrap CI.",
        "",
        "## In-sample (all 120) — fixed rules",
        "",
        "| rule | hit2% | mean reg2 pp | o→d | d→o | DM% | F reg | N reg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scored = []
    for key in rules:
        if f"reg2_{key}" not in rows[0]:
            continue
        e = eval_rule(rows, key)
        scored.append((key, e))
    scored.sort(key=lambda x: (x[1]["reg2"], -x[1]["hit2"]))
    for key, e in scored[:25]:
        lines.append(
            f"| {key} | {100*e['hit2']:.1f} | {e['reg2']:+.3f} | {e['o2d']} | {e['d2o']} | "
            f"{100*e['n_dm']/e['n']:.0f} | {e.get('F_reg2', float('nan')):+.3f} | {e.get('N_reg2', float('nan')):+.3f} |"
        )

    lines += ["", "## Leave-one-cell-out tuned", ""]
    loo_specs = [
        ("hyb_opt{hp}", ["0", "01", "025", "05", "10"], "hyb_dm_opt λ"),
        ("boot_lcb{hp}", ["00", "05", "10", "1645", "196"], "boot LCB c"),
    ]
    # Map λ tags used in runner: 0.0->0, 0.1->01, 0.25->025, 0.5->05, 1.0->10
    # LCB: 0.0->00, 0.5->05, 1.0->10, 1.645->1645, 1.96->196
    lines.append("| family | OOS hit2% | OOS reg2 | o→d | d→o | chosen hps |")
    lines.append("|---|---:|---:|---:|---:|---|")
    loo_results = {}
    # hyb opt
    def loo_family(prefix: str, tags: list[str]):
        cells = sorted(set(r["cell_id"] for r in rows))
        chosen = []
        regs, hits = [], []
        o2d = d2o = 0
        for hold in cells:
            train = [r for r in rows if r["cell_id"] != hold]
            best_tag, best_reg = None, 1e9
            for tag in tags:
                key = f"{prefix}{tag}"
                if f"reg2_{key}" not in train[0]:
                    continue
                rg = float(np.mean([r[f"reg2_{key}"] for r in train]))
                if rg < best_reg - 1e-12:
                    best_reg, best_tag = rg, tag
            chosen.append(best_tag)
            key = f"{prefix}{best_tag}"
            for r in rows:
                if r["cell_id"] != hold:
                    continue
                p = r[f"pick_{key}"]
                regs.append(r[f"reg2_{key}"])
                hits.append(int(p == r["oracle2"]))
                o2d += int(r["oracle2"] == "opc" and p == "dm")
                d2o += int(r["oracle2"] == "dm" and p == "opc")
        return dict(
            hit2=float(np.mean(hits)), reg2=float(np.mean(regs)),
            o2d=o2d, d2o=d2o, hps=dict(Counter(chosen)),
        ), chosen

    for prefix, tags, label in [
        ("hyb_opt", ["00", "01", "025", "05", "10"], "hyb_dm_opt"),
        ("boot_lcb", ["00", "05", "10", "1645", "196"], "boot_lcb"),
        ("soft_lcb10_opt", ["00", "10"], "soft_lcb1+opt"),
        ("soft_lcb05_opt", ["00", "10"], "soft_lcb0.5+opt"),
        ("soft_lcb00_opt", ["00", "10"], "soft_lcb0+opt"),
        ("soft_lcb1645_opt", ["00", "10"], "soft_lcb1.645+opt"),
    ]:
        # check keys exist
        if f"reg2_{prefix}{tags[0]}" not in rows[0] and f"pick_{prefix}{tags[0]}" not in rows[0]:
            continue
        e, _ = loo_family(prefix, tags)
        loo_results[label] = e
        lines.append(
            f"| {label} | {100*e['hit2']:.1f} | {e['reg2']:+.3f} | {e['o2d']} | {e['d2o']} | {e['hps']} |"
        )

    # Fixed baselines with bootstrap CI
    lines += ["", "## Bootstrap CI on mean reg2 (cell-stratified, B=2000)", ""]
    lines.append("| rule | mean | 95% CI | o→d |")
    lines.append("|---|---:|---|---:|")
    for key in ("hyb002", "soft", "boot_p10", "boot_lcb10", "boot_lcb1645", "hyb_opt01", "hyb_opt025"):
        if f"reg2_{key}" not in rows[0]:
            continue
        mu, lo, hi = bootstrap_ci(rows, key)
        e = eval_rule(rows, key)
        lines.append(f"| {key} | {mu:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {e['o2d']} |")

    # Verdict
    lines += ["", "## Verdict", ""]
    base = eval_rule(rows, "hyb002")
    lines.append(
        f"- Control `hyb002`: hit2={100*base['hit2']:.1f}%, reg2={base['reg2']:+.3f}, "
        f"OPC→DM={base['o2d']}."
    )
    if loo_results:
        best = min(loo_results.items(), key=lambda kv: kv[1]["reg2"])
        lines.append(
            f"- Best LOO family: **{best[0]}** OOS reg2={best[1]['reg2']:+.3f}, "
            f"OPC→DM={best[1]['o2d']} (hps={best[1]['hps']})."
        )
        ok = (
            best[1]["reg2"] <= base["reg2"] + 0.05
            and best[1]["o2d"] < base["o2d"]
        )
        lines.append(
            "- Protocol pass (reg ≤ hyb+0.05 **and** fewer OPC→DM): "
            + ("**YES**" if ok else "**NO** — keep hyb002; report tradeoff.")
        )
    lines.append("")
    MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {MD}")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
