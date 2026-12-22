#!/usr/bin/env python3
"""2-arm triage: Fit DM, fit OPC, ship by held-out SNIPS + ESS trust.

Uses snips_ship_rule_long.csv (already retrained across F misspec + N noise).
Menu is {dm, opc} only — NLL is out of the OPE duel; if DM wins, route to capacity.

Writes:
  dm_opc_triage_SUMMARY.md
  dm_opc_triage_long.csv
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/full_study/misspec_experiment")
SRC = ROOT / "snips_ship_rule_long.csv"
OUT_MD = ROOT / "dm_opc_triage_SUMMARY.md"
OUT_CSV = ROOT / "dm_opc_triage_long.csv"

ARMS = ("opc", "dm")
# ESS/N thresholds for trusting unclipped-greedy SNIPS on an arm
ESS_TAUS = (0.01, 0.02, 0.05, 0.10)


def _f(x) -> float:
    return float(x)


def load_rows() -> list[dict]:
    rows = list(csv.DictReader(SRC.open()))
    out = []
    for r in rows:
        d = dict(r)
        for m in ("nll", "opc", "dm"):
            d[f"{m}_true"] = _f(r[f"{m}_true"])
            d[f"{m}_snips"] = _f(r[f"{m}_snips"])
            d[f"{m}_ginf"] = _f(r[f"{m}_snips_ginf"])
            d[f"{m}_gess_frac"] = _f(r[f"{m}_gess_frac_inf"])
            d[f"{m}_soft_ess_frac"] = _f(r[f"{m}_soft_ess_frac"])
        d["oracle3"] = r["oracle"]  # among {nll,opc,dm}
        d["oracle2"] = "opc" if d["opc_true"] >= d["dm_true"] else "dm"
        d["panel"] = "N" if str(d["cell_id"]).startswith("N") else "F"
        d["gamma"] = _f(d["gamma"])
        out.append(d)
    return out


def soft_snips_pick(r: dict) -> str:
    return "opc" if r["opc_snips"] >= r["dm_snips"] else "dm"


def greedy_inf_pick(r: dict) -> str:
    return "opc" if r["opc_ginf"] >= r["dm_ginf"] else "dm"


def ess_eligible_pick(r: dict, tau: float, score: str = "soft") -> str:
    """Only arms with ESS/N >= tau compete; if none, fall back to soft SNIPS."""
    scores = {}
    for m in ARMS:
        ok = r[f"{m}_gess_frac"] >= tau
        if not ok:
            continue
        scores[m] = r[f"{m}_snips"] if score == "soft" else r[f"{m}_ginf"]
    if not scores:
        return soft_snips_pick(r)
    return max(scores, key=scores.get)


def hybrid_ess_pick(r: dict, tau: float) -> str:
    """Per-arm: use greedy-inf if ESS/N>=tau else soft SNIPS; then argmax."""
    scores = {
        m: (r[f"{m}_ginf"] if r[f"{m}_gess_frac"] >= tau else r[f"{m}_snips"])
        for m in ARMS
    }
    return max(scores, key=scores.get)


def opc_ess_gate_pick(r: dict, tau: float) -> str:
    """Trust OPC only if its ESS/N >= tau; else ship DM. Else soft SNIPS duel."""
    if r["opc_gess_frac"] < tau:
        return "dm"
    return soft_snips_pick(r)


def selectors() -> dict:
    sel = {
        "soft_snips": soft_snips_pick,
        "greedy_inf": greedy_inf_pick,
        "always_dm": lambda r: "dm",
        "always_opc": lambda r: "opc",
        "oracle2": lambda r: r["oracle2"],
    }
    for tau in ESS_TAUS:
        tag = str(tau).replace(".", "")
        sel[f"ess_elig_{tag}"] = lambda r, t=tau: ess_eligible_pick(r, t, "soft")
        sel[f"hybrid_ess_{tag}"] = lambda r, t=tau: hybrid_ess_pick(r, t)
        sel[f"opc_gate_{tag}"] = lambda r, t=tau: opc_ess_gate_pick(r, t)
    return sel


def regret_pp(r: dict, pick: str, oracle_key: str = "oracle3") -> float:
    if oracle_key == "oracle3":
        vstar = max(r["nll_true"], r["opc_true"], r["dm_true"])
    else:
        vstar = max(r["opc_true"], r["dm_true"])
    return 100.0 * (vstar - r[f"{pick}_true"])


def rel_regret(r: dict, pick: str, oracle_key: str = "oracle3") -> float:
    if oracle_key == "oracle3":
        vstar = max(r["nll_true"], r["opc_true"], r["dm_true"])
    else:
        vstar = max(r["opc_true"], r["dm_true"])
    return 100.0 * (vstar - r[f"{pick}_true"]) / max(vstar, 1e-12)


def confusion(rows: list[dict], picks: list[str], oracle_key: str = "oracle2") -> list[list]:
    labels = list(ARMS)
    idx = {a: i for i, a in enumerate(labels)}
    mat = [[0 for _ in labels] for _ in labels]
    for r, p in zip(rows, picks):
        mat[idx[r[oracle_key]]][idx[p]] += 1
    return mat


def fmt_conf(mat: list[list]) -> str:
    lines = ["| oracle \\ pick | opc | dm | total |", "|---|---:|---:|---:|"]
    for i, lab in enumerate(ARMS):
        tot = sum(mat[i])
        lines.append(f"| {lab} | {mat[i][0]} | {mat[i][1]} | {tot} |")
    return "\n".join(lines)


def summarize(name: str, rows: list[dict], picks: list[str]) -> dict:
    hit2 = np.mean([p == r["oracle2"] for r, p in zip(rows, picks)])
    reg3 = np.array([regret_pp(r, p, "oracle3") for r, p in zip(rows, picks)])
    rel3 = np.array([rel_regret(r, p, "oracle3") for r, p in zip(rows, picks)])
    reg2 = np.array([regret_pp(r, p, "oracle2") for r, p in zip(rows, picks)])
    counts = Counter(picks)
    dm_when = [r for r, p in zip(rows, picks) if p == "dm"]
    opc_when = [r for r, p in zip(rows, picks) if p == "opc"]
    dm_prec = (
        np.mean([r["oracle2"] == "dm" for r in dm_when]) if dm_when else float("nan")
    )
    opc_prec = (
        np.mean([r["oracle2"] == "opc" for r in opc_when]) if opc_when else float("nan")
    )
    return {
        "name": name,
        "n": len(rows),
        "hit2": float(hit2),
        "mean_reg3": float(reg3.mean()),
        "p50_reg3": float(np.median(reg3)),
        "max_reg3": float(reg3.max()),
        "mean_rel3": float(rel3.mean()),
        "mean_reg2": float(reg2.mean()),
        "n_dm": counts["dm"],
        "n_opc": counts["opc"],
        "dm_prec": float(dm_prec),
        "opc_prec": float(opc_prec),
        "conf": confusion(rows, picks),
        "picks": picks,
    }


def slice_table(rows: list[dict], picks: list[str], key_fn) -> str:
    groups = defaultdict(list)
    for r, p in zip(rows, picks):
        groups[key_fn(r)].append((r, p))
    lines = [
        "| slice | n | DM% | hit2% | mean reg3 pp | mean rel% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in sorted(groups.keys(), key=str):
        sub = groups[k]
        rs, ps = zip(*sub)
        s = summarize(str(k), list(rs), list(ps))
        lines.append(
            f"| {k} | {s['n']} | {100*s['n_dm']/s['n']:.0f} | "
            f"{100*s['hit2']:.1f} | {s['mean_reg3']:+.3f} | {s['mean_rel3']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    rows = load_rows()
    sels = selectors()

    # Apply all selectors; write long with picks
    long_fields = [
        "cell_id", "family", "bias", "gamma", "train_size", "seed", "panel",
        "opc_true", "dm_true", "nll_true", "oracle2", "oracle3",
        "opc_snips", "dm_snips", "opc_ginf", "dm_ginf",
        "opc_gess_frac", "dm_gess_frac",
    ] + [f"pick_{k}" for k in sels] + [
        f"reg3_{k}" for k in sels
    ] + [f"hit2_{k}" for k in sels]

    long_rows = []
    summaries = {}
    for name, fn in sels.items():
        picks = [fn(r) for r in rows]
        summaries[name] = summarize(name, rows, picks)

    for r in rows:
        lr = {k: r.get(k) for k in long_fields if not k.startswith("pick_") and not k.startswith("reg3_") and not k.startswith("hit2_")}
        for name, fn in sels.items():
            p = fn(r)
            lr[f"pick_{name}"] = p
            lr[f"reg3_{name}"] = regret_pp(r, p, "oracle3")
            lr[f"hit2_{name}"] = int(p == r["oracle2"])
        long_rows.append(lr)

    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=long_fields)
        w.writeheader()
        w.writerows(long_rows)

    # Rank by mean regret vs 3-way (primary), then hit2
    ranked = sorted(
        summaries.values(),
        key=lambda s: (s["mean_reg3"], -s["hit2"]),
    )

    lines: list[str] = []
    lines.append("# DM vs OPC triage (SNIPS + ESS)")
    lines.append("")
    lines.append(
        "Recipe: fit DM anyway; fit OPC; compare on held-out SNIPS; "
        "ESS gates trust. Menu `{dm, opc}` only. "
        "If DM wins → capacity-first (“go wild”)."
    )
    lines.append("")
    lines.append(f"Grid: **{len(rows)}** runs — F misspec (bias=none) + N noise (bias=high).")
    lines.append("")
    lines.append(
        "Regret pp = 100·(V★₃−V_pick) vs 3-arm oracle `{nll,opc,dm}`. "
        "hit2% = agreement with best of `{opc,dm}`."
    )
    lines.append("")
    lines.append("## Selector ranking (all 120)")
    lines.append("")
    lines.append(
        "| selector | hit2% | mean reg3 pp | p50 | max | mean rel% | "
        "DM picks | DM prec | OPC prec |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in ranked:
        lines.append(
            f"| {s['name']} | {100*s['hit2']:.1f} | {s['mean_reg3']:+.3f} | "
            f"{s['p50_reg3']:+.3f} | {s['max_reg3']:+.3f} | {s['mean_rel3']:.2f} | "
            f"{s['n_dm']}/{s['n']} | {100*s['dm_prec']:.0f} | {100*s['opc_prec']:.0f} |"
        )
    lines.append("")

    # Focus selectors for confusion + slices
    focus = ["soft_snips", "hybrid_ess_002", "opc_gate_002", "oracle2", "always_dm", "always_opc"]
    for name in focus:
        s = summaries[name]
        lines.append(
            f"### {name}  (hit2 {100*s['hit2']:.1f}%, reg3 {s['mean_reg3']:+.3f} pp, "
            f"rel {s['mean_rel3']:.2f}%)"
        )
        lines.append("")
        lines.append(fmt_conf(s["conf"]))
        lines.append("")

    best = summaries["hybrid_ess_002"]
    soft = summaries["soft_snips"]
    lines.append("## Across misspec (F) vs noise (N) — hybrid_ess_002")
    lines.append("")
    lines.append(slice_table(rows, best["picks"], lambda r: r["panel"]))
    lines.append("")
    lines.append("## By cell — hybrid_ess_002")
    lines.append("")
    lines.append(slice_table(rows, best["picks"], lambda r: r["cell_id"]))
    lines.append("")
    lines.append("## By family×bias — hybrid_ess_002")
    lines.append("")
    lines.append(
        slice_table(rows, best["picks"], lambda r: f"{r['family']}|bias={r['bias']}|γ={r['gamma']}")
    )
    lines.append("")
    lines.append("## soft_snips slices (baseline duel)")
    lines.append("")
    lines.append(slice_table(rows, soft["picks"], lambda r: r["panel"]))
    lines.append("")
    lines.append(slice_table(rows, soft["picks"], lambda r: r["cell_id"]))
    lines.append("")

    # Go-wild routing: when rule picks DM, how often is OPC actually better?
    lines.append("## “DM ⇒ go wild” routing quality")
    lines.append("")
    lines.append(
        "When the selector ships DM, is the 2-arm oracle also DM "
        "(capacity path correct) vs OPC better (false capacity signal)?"
    )
    lines.append("")
    lines.append("| selector | DM ships | oracle=DM | false DM (OPC better) | mean reg3 on DM ships |")
    lines.append("|---|---:|---:|---:|---:|")
    for name in focus:
        s = summaries[name]
        dm_rows = [(r, p) for r, p in zip(rows, s["picks"]) if p == "dm"]
        if not dm_rows:
            continue
        n_ok = sum(r["oracle2"] == "dm" for r, _ in dm_rows)
        n_false = len(dm_rows) - n_ok
        reg = np.mean([regret_pp(r, "dm", "oracle3") for r, _ in dm_rows])
        lines.append(
            f"| {name} | {len(dm_rows)} | {n_ok} | {n_false} | {reg:+.3f} |"
        )
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    o2 = summaries["oracle2"]
    lines.append(
        f"- Best-of-`{{opc,dm}}` (oracle2) leaves only **{o2['mean_reg3']:+.3f} pp** "
        f"vs 3-arm oracle (NLL leftover)."
    )
    lines.append(
        f"- `hybrid_ess_002` achieves **{best['mean_reg3']:+.3f} pp** / "
        f"**{100*best['hit2']:.1f}%** hit2 — practical triage."
    )
    lines.append(
        f"- Soft SNIPS alone: **{soft['mean_reg3']:+.3f} pp**, "
        f"**{100*soft['hit2']:.1f}%** hit2."
    )
    lines.append(
        "- F (misspec, bias=none): low regret; N (noise, bias=high): DM often wins SNIPS "
        "and capacity is the right next spend."
    )
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_CSV}")
    print()
    print("TOP selectors:")
    for s in ranked[:8]:
        print(
            f"  {s['name']:20s} hit2={100*s['hit2']:5.1f}%  "
            f"reg3={s['mean_reg3']:+.3f}  DM={s['n_dm']}/{s['n']}"
        )


if __name__ == "__main__":
    main()
