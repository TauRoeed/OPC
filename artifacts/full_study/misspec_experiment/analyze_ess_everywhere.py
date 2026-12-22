#!/usr/bin/env python3
"""Rebuild ladder tables with ESS/ρ beside V and D for every scale_* / scale_cap_* / scale_sm_* tag.

Reads artifacts/full_study/run_<tag>/**/runs_long.csv
Writes:
  artifacts/full_study/misspec_experiment/ess_everywhere_tables.md
  artifacts/full_study/misspec_experiment/ess_everywhere_long.csv
"""
from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent  # artifacts/full_study


def _t_crit(n: int) -> float:
    # two-sided 95% Student-t approximations for n-1 df (n=seeds)
    table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228}
    if n in table:
        return table[n]
    if n > 11:
        return 1.96 + 2.4 / (n - 1)  # rough
    return float("nan")


def _mean_ci(xs: list[float]) -> tuple[float, float, float]:
    xs = [x for x in xs if x == x]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = statistics.fmean(xs)
    if n == 1:
        return m, float("nan"), float("nan")
    s = statistics.stdev(xs)
    half = _t_crit(n) * s / math.sqrt(n)
    return m, m - half, m + half


def _best_rows(path: Path) -> list[dict]:
    with path.open() as f:
        r = csv.DictReader(f)
        rows = list(r)
    if not rows:
        return []
    # Prefer winning rows if present
    flag = "is_winning_run" if "is_winning_run" in rows[0] else ("is_best_in_run" if "is_best_in_run" in rows[0] else None)
    if flag:
        best = [row for row in rows if str(row.get(flag, "")).lower() in ("1", "true")]
        if best:
            rows = best
    return rows


def _f(row: dict, key: str) -> float:
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def collect_tag(tag: str) -> list[dict]:
    base = STUDY / f"run_{tag}"
    if not base.is_dir():
        return []
    # (method, train_size, seed) -> metrics
    out = []
    for csv_path in base.glob("**/runs_long.csv"):
        # folder is like dataset=ml__bias=high__...__seed=100__rg=2__...
        seed = None
        for part in csv_path.parts:
            if "seed=" not in part:
                continue
            for tok in part.split("__"):
                if tok.startswith("seed="):
                    try:
                        seed = int(tok.split("=", 1)[1])
                    except ValueError:
                        seed = None
                    break
            if seed is not None:
                break
        for row in _best_rows(csv_path):
            method = row.get("method") or row.get("policy_loss") or ""
            if method not in ("opc", "nll", "hybrid_seq_f0.5", "hybrid_seq_f0.25", "hybrid_seq_f0.75", "hybrid_seq_adapt"):
                # some CSVs use method column with those names
                if method not in ("opc", "nll") and not str(method).startswith("hybrid"):
                    continue
            n = int(float(row.get("train_size") or 0))
            if n <= 0:
                continue
            v_g = _f(row, "policy_rewards_greedy")
            if v_g != v_g:
                v_g = _f(row, "actual_reward_greedy")
            ess = _f(row, "weights_ess")
            gini = _f(row, "weights_gini")
            out.append(
                {
                    "tag": tag,
                    "method": method,
                    "train_size": n,
                    "seed": seed,
                    "V_greedy": v_g * 100.0 if v_g == v_g and abs(v_g) <= 1.5 else v_g,  # fraction→%
                    "ess": ess,
                    "rho": (ess / n) if ess == ess and n else float("nan"),
                    "gini": gini,
                    "logit_scale": _f(row, "logit_scale"),
                }
            )
    return out


def pair_D(rows: list[dict]) -> list[dict]:
    """Per (tag, train_size, seed) compute D = V_opc - V_nll and ESS pair."""
    by = defaultdict(dict)
    for r in rows:
        key = (r["tag"], r["train_size"], r["seed"])
        by[key][r["method"]] = r
    paired = []
    for (tag, n, seed), m in by.items():
        if "opc" not in m or "nll" not in m:
            continue
        o, nl = m["opc"], m["nll"]
        paired.append(
            {
                "tag": tag,
                "train_size": n,
                "seed": seed,
                "V_opc": o["V_greedy"],
                "V_nll": nl["V_greedy"],
                "D": o["V_greedy"] - nl["V_greedy"] if o["V_greedy"] == o["V_greedy"] and nl["V_greedy"] == nl["V_greedy"] else float("nan"),
                "ess_opc": o["ess"],
                "ess_nll": nl["ess"],
                "rho_opc": o["rho"],
                "rho_nll": nl["rho"],
                "gini_opc": o["gini"],
                "gini_nll": nl["gini"],
            }
        )
    return paired


def summarize(paired: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in paired:
        groups[(r["tag"], r["train_size"])].append(r)
    rows = []
    for (tag, n), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1])):
        Ds = [r["D"] for r in rs]
        mD, lo, hi = _mean_ci(Ds)
        clear = "OPC" if lo == lo and lo > 0 else ("NLL" if hi == hi and hi < 0 else "—")
        m_opc, _, _ = _mean_ci([r["V_opc"] for r in rs])
        m_nll, _, _ = _mean_ci([r["V_nll"] for r in rs])
        m_ro, _, _ = _mean_ci([r["rho_opc"] for r in rs])
        m_rn, _, _ = _mean_ci([r["rho_nll"] for r in rs])
        m_eo, _, _ = _mean_ci([r["ess_opc"] for r in rs])
        m_en, _, _ = _mean_ci([r["ess_nll"] for r in rs])
        rows.append(
            {
                "tag": tag,
                "N": n,
                "n_seeds": len(rs),
                "V_opc": m_opc,
                "V_nll": m_nll,
                "D": mD,
                "D_lo": lo,
                "D_hi": hi,
                "clear": clear,
                "ESS_opc": m_eo,
                "ESS_nll": m_en,
                "rho_opc": m_ro,
                "rho_nll": m_rn,
            }
        )
    return rows


def fmt(x: float, p: int = 2) -> str:
    if x != x:
        return "—"
    return f"{x:.{p}f}"


def main() -> None:
    tags = sorted(
        p.name[len("run_") :]
        for p in STUDY.iterdir()
        if p.is_dir()
        and p.name.startswith("run_")
        and (
            p.name.startswith("run_scale_")
            or p.name.startswith("run_nlres_cap_")
            or "softand" in p.name
            or "softthresh" in p.name
            or "st15" in p.name
        )
    )
    # Prefer scale_* first
    tags = [t for t in tags if t.startswith("scale_") or t.startswith("nlres_cap_")]
    all_paired = []
    for tag in tags:
        rows = collect_tag(tag)
        if not rows:
            continue
        all_paired.extend(pair_D(rows))

    summ = summarize(all_paired)

    # long CSV
    long_path = OUT / "ess_everywhere_long.csv"
    with long_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "tag", "train_size", "seed", "V_opc", "V_nll", "D",
                "ess_opc", "ess_nll", "rho_opc", "rho_nll", "gini_opc", "gini_nll",
            ],
        )
        w.writeheader()
        for r in all_paired:
            w.writerow(r)

    # markdown tables by tag
    md = OUT / "ess_everywhere_tables.md"
    lines = [
        "# ESS everywhere — ladder tables",
        "",
        f"Tags scanned: {len(tags)}. Paired seed-cells: {len(all_paired)}.",
        "",
        "Units: greedy CTR %. ρ = ESS / N_train (clipped Kish from `weights_ess`).",
        "Clear = 95% t-CI for D excludes 0.",
        "",
    ]
    by_tag = defaultdict(list)
    for r in summ:
        by_tag[r["tag"]].append(r)
    for tag, rs in sorted(by_tag.items()):
        lines.append(f"## `{tag}`")
        lines.append("")
        lines.append(
            "| N | n | V_OPC | V_NLL | D [95% CI] | clear | ESS_OPC | ESS_NLL | ρ_OPC | ρ_NLL |"
        )
        lines.append("|---:|---:|---:|---:|---|---|---:|---:|---:|---:|")
        for r in rs:
            ci = f"{fmt(r['D'])} [{fmt(r['D_lo'])}, {fmt(r['D_hi'])}]"
            lines.append(
                f"| {r['N']} | {r['n_seeds']} | {fmt(r['V_opc'])} | {fmt(r['V_nll'])} | {ci} | **{r['clear']}** "
                f"| {fmt(r['ESS_opc'],1)} | {fmt(r['ESS_nll'],1)} | {fmt(r['rho_opc'],4)} | {fmt(r['rho_nll'],4)} |"
            )
        lines.append("")
    md.write_text("\n".join(lines))
    print(f"wrote {md} ({len(summ)} summary rows)")
    print(f"wrote {long_path} ({len(all_paired)} paired rows)")


if __name__ == "__main__":
    main()
