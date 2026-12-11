#!/usr/bin/env python3
"""Pessimistic / unclipped variants of C and g (follow-up to usage_regime_g).

Same Paper A/B cells. For each seed compute (clip:10 and unclipped IPS):
  C, C_se, C_lcb/ucb (±1.96 SE)
  ||g||, g_se, g_lcb = max(0, ||g|| − 1.96 SE)

Routing rules evaluated for F1 specificity vs residual power:
  R0  |C_z|<1.96                         (point null; previous)
  R1  C CI covers 0                      (same as R0 for 1D)
  R2  |C|_lcb := max(0,|C|−1.96 SE)==0   (pessimistic: ETO-OK only if LCB of |C| is 0)
  R3  g_lcb <= median g_lcb(γ=0@100k)    (relative: DR if g_lcb exceeds clean baseline)
  R4  R2 OR (g_lcb > clean baseline)     (union: C-LCB misspec OR g-LCB elevated)
  R5  unclipped versions of R2/R4

Writes:
  usage_regime_g_pessimistic_long.csv
  usage_regime_g_pessimistic_SUMMARY.md
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from models.models import RegressionModel
from training.trainer_trials import (
    LOGGED_RUN_IDX,
    _reward_action_context,
    build_regression_split_cache,
)
from utils.representation_bias import WorldConfig, build_world
from utils.seeding import derive_seed

import importlib.util

def _load_g_mod():
    p = Path(__file__).resolve().parent / "run_usage_regime_g.py"
    spec = importlib.util.spec_from_file_location("usage_regime_g", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

_g = _load_g_mod()
CELLS = _g.CELLS
SEEDS = _g.SEEDS
SPECS = _g.SPECS
VAL_SIZE = _g.VAL_SIZE
REG_SIZE = _g.REG_SIZE
N_FOLDS = _g.N_FOLDS
soft_mu_item = _g.soft_mu_item
join_gaps = _g.join_gaps
_mean_ci = _g._mean_ci

ROOT = Path("artifacts/full_study")
OUT = ROOT / "misspec_experiment"
CLIP_M = 10.0
Z95 = 1.96


def build_dataset(seed: int, kind: str, spec: str, gamma: float) -> dict:
    X = np.load("BPR/embeddings/ml_user_factors.npy")
    A = np.load("BPR/embeddings/ml_item_factors.npy")
    ib = np.load("BPR/embeddings/ml_item_bias.npy")
    rk = "none" if float(gamma) <= 0 else kind
    g = 0.0 if float(gamma) <= 0 else float(gamma)
    return build_world(
        X, A, "none", seed=int(seed), config=WorldConfig(), item_bias=ib,
        residual_gamma=g, residual_kind=rk, residual_spec=spec,
    )


def _ips(pscore: np.ndarray, clip: float | None) -> np.ndarray:
    w = 1.0 / np.maximum(np.asarray(pscore, dtype=np.float64), 1e-12)
    if clip is not None:
        w = np.minimum(w, float(clip))
    return w


def _summarize_user_cluster(contrib: np.ndarray, w_signed: np.ndarray, users_c: np.ndarray) -> dict:
    by_u = defaultdict(list)
    c_by_u = defaultdict(list)
    for i, u in enumerate(users_c):
        by_u[int(u)].append(contrib[i])
        c_by_u[int(u)].append(w_signed[i])
    u_means = np.stack([np.mean(v, axis=0) for v in by_u.values()], axis=0)
    g_u = u_means.mean(axis=0)
    n_u = u_means.shape[0]
    d = g_u.shape[0]
    cov = np.cov(u_means.T, ddof=1) / max(n_u, 1) if n_u > 1 else np.eye(d) * 1e-12
    g_norm = float(np.linalg.norm(g_u))
    if g_norm > 1e-12:
        uhat = g_u / g_norm
        se_norm = float(np.sqrt(max(float(uhat @ cov @ uhat), 0.0)))
    else:
        se_norm = float(np.sqrt(max(float(np.trace(cov)), 0.0)))
    g_z = g_norm / se_norm if se_norm > 1e-12 else 0.0
    g_lcb = max(0.0, g_norm - Z95 * se_norm)
    g_ucb = g_norm + Z95 * se_norm

    u_c = np.array([np.mean(v) for v in c_by_u.values()], dtype=np.float64)
    C = float(u_c.mean())
    C_se = float(u_c.std(ddof=1) / np.sqrt(len(u_c))) if len(u_c) > 1 else float("nan")
    C_z = C / C_se if C_se and C_se > 1e-12 else 0.0
    C_lcb = C - Z95 * C_se
    C_ucb = C + Z95 * C_se
    absC_lcb = max(0.0, abs(C) - Z95 * C_se)
    return dict(
        g_norm=g_norm, g_se=se_norm, g_z=float(g_z), g_lcb=g_lcb, g_ucb=g_ucb,
        C=C, C_se=C_se, C_z=float(C_z), C_lcb=C_lcb, C_ucb=C_ucb,
        absC_lcb=absC_lcb, n_users=int(n_u),
    )


def score_both(dataset, train, seed: int, tau: float) -> dict:
    """One CF pass → clipped and unclipped C/g + LCBs."""
    action_context = _reward_action_context(dataset, dataset["our_a"])
    users = np.asarray(train["x_idx"], dtype=np.int64)
    x = np.asarray(train["x"], dtype=np.float64)
    a = np.asarray(train["a"], dtype=np.int64)
    r = np.asarray(train["r"], dtype=np.float64)
    pscore = np.asarray(train["pscore"], dtype=np.float64)
    ac = np.asarray(action_context, dtype=np.float64)
    inv_tau = 1.0 / max(float(tau), 1e-8)

    unique = np.unique(users)
    rng = np.random.default_rng(derive_seed(int(seed), "usage-regime-g", "q-folds"))
    order = unique.copy()
    rng.shuffle(order)
    folds = [np.asarray(f, dtype=np.int64) for f in np.array_split(order, N_FOLDS) if len(f)]

    def accumulate(clip: float | None):
        pieces, w_pieces, users_parts, raw_w = [], [], [], []
        for held in folds:
            fit_mask = np.isin(users, held, invert=True)
            held_mask = np.isin(users, held)
            model = RegressionModel(
                n_actions=int(dataset["n_actions"]),
                action_context=action_context,
                base_model=LogisticRegression(C=1.0, max_iter=200, random_state=12345),
                features="interaction",
            )
            model.fit(x[fit_mask], a[fit_mask], r[fit_mask], pscore=pscore[fit_mask])
            q_h = model.predict_pairs(x[held_mask], a[held_mask])
            held_users = users[held_mask]
            xh = x[held_mask]
            first = {}
            for i, u in enumerate(held_users):
                ui = int(u)
                if ui not in first:
                    first[ui] = xh[i]
            uniq_h = np.array(sorted(first.keys()), dtype=np.int64)
            U = np.stack([first[int(u)] for u in uniq_h], axis=0)
            mu = soft_mu_item(model, U, tau)
            mu_by = {int(u): mu[i] for i, u in enumerate(uniq_h)}
            w = _ips(pscore[held_mask], clip)
            w_res = w * (r[held_mask] - q_h)
            d_a = ac.shape[1]
            n = len(held_users)
            contrib = np.zeros((n, 2 * d_a), dtype=np.float64)
            for i in range(n):
                delta = ac[int(a[held_mask][i])] - mu_by[int(held_users[i])]
                scale = w_res[i] * inv_tau
                contrib[i, :d_a] = scale * delta
                contrib[i, d_a:] = scale * (xh[i] * delta)
            pieces.append(contrib)
            w_pieces.append(w_res)
            users_parts.append(held_users)
            raw_w.append(w)
        contrib = np.concatenate(pieces)
        w_signed = np.concatenate(w_pieces)
        users_c = np.concatenate(users_parts)
        ww = np.concatenate(raw_w)
        out = _summarize_user_cluster(contrib, w_signed, users_c)
        out["w_p50"] = float(np.median(ww))
        out["w_p99"] = float(np.quantile(ww, 0.99))
        out["w_max"] = float(ww.max())
        out["w_mean"] = float(ww.mean())
        # Kish ESS of IPS weights
        out["ess_frac"] = float((ww.sum() ** 2) / max((ww ** 2).sum() * len(ww), 1e-300))
        return out

    # CF models fit twice (clip vs raw) — acceptable; fold RNG identical via derive_seed
    clip = accumulate(CLIP_M)
    raw = accumulate(None)
    flat = {}
    for prefix, d in (("clip", clip), ("raw", raw)):
        for k, v in d.items():
            flat[f"{prefix}_{k}"] = v
    return flat


def one_cell(cell_id, family_key, gamma, n, run_tag, seed) -> dict:
    kind, spec = SPECS[family_key]
    dataset = build_dataset(seed, kind, spec, gamma)
    cache = build_regression_split_cache(
        dataset, [6250, 25000, 100000],
        val_size=VAL_SIZE, regression_size=REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    train = cache[(int(n), LOGGED_RUN_IDX)]["train_data"]
    tau = float(dataset.get("policy_temperature", 1.0))
    score = score_both(dataset, train, seed, tau)
    gaps = join_gaps(run_tag, seed, n)
    return dict(
        cell_id=cell_id, family=family_key, gamma=float(gamma), train_size=int(n),
        seed=int(seed), run_tag=run_tag, tau=tau, **score, **gaps,
    )


def _rate(rows, pred) -> float:
    if not rows:
        return float("nan")
    return float(np.mean([1.0 if pred(r) else 0.0 for r in rows]))


def summarize(rows: list[dict]) -> str:
    by = defaultdict(list)
    for r in rows:
        by[r["cell_id"]].append(r)

    # clean baseline for relative g rule: median g_lcb at γ=0, N=100k
    clean = by.get("F1_g0_n100k", [])
    base_clip = float(np.median([r["clip_g_lcb"] for r in clean])) if clean else float("nan")
    base_raw = float(np.median([r["raw_g_lcb"] for r in clean])) if clean else float("nan")

    lines = [
        "# Pessimistic / unclipped C,g follow-up",
        "",
        f"Clean baseline median g_lcb @ γ=0,N=100k: clip={base_clip:.4g}, raw={base_raw:.4g}",
        "",
        "## Per-cell means",
        "",
        "| cell | D_DM | clip C | clip |C|_lcb | clip g_lcb | raw C | raw |C|_lcb | raw g_lcb | raw w_p99 | raw ess |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cell_id, *_rest in CELLS:
        rs = by[cell_id]
        if not rs:
            continue
        ddm = float(np.nanmean([r["D_DM"] for r in rs]))
        lines.append(
            "| {cid} | {ddm:+.2f} | {c:+.4g} | {acl:.4g} | {gl:.4g} | {rc:+.4g} | {racl:.4g} | {rgl:.4g} | {wp:.4g} | {ess:.3f} |".format(
                cid=cell_id, ddm=ddm,
                c=float(np.mean([r["clip_C"] for r in rs])),
                acl=float(np.mean([r["clip_absC_lcb"] for r in rs])),
                gl=float(np.mean([r["clip_g_lcb"] for r in rs])),
                rc=float(np.mean([r["raw_C"] for r in rs])),
                racl=float(np.mean([r["raw_absC_lcb"] for r in rs])),
                rgl=float(np.mean([r["raw_g_lcb"] for r in rs])),
                wp=float(np.mean([r["raw_w_p99"] for r in rs])),
                ess=float(np.mean([r["raw_ess_frac"] for r in rs])),
            )
        )

    # F1 = γ0 at 25k+100k; residual = F2+F3 cells
    f1 = by["F1_g0_n25k"] + by["F1_g0_n100k"]
    resid = by["F2_st_g0.5"] + by["F2_rstar_g1.0"] + by["F3_softand_g0.5"] + by["F3_rstar_g0.75"]
    # high-DR residual only (R* cells) for power where D_DM is large
    resid_hi = by["F2_rstar_g1.0"] + by["F3_rstar_g0.75"]

    def rules(prefix, base):
        return {
            "R0_|Cz|<1.96": lambda r: abs(r[f"{prefix}_C_z"]) < 1.96,
            "R2_|C|_lcb==0": lambda r: r[f"{prefix}_absC_lcb"] <= 1e-15,
            "R3_g_lcb<=base": lambda r: r[f"{prefix}_g_lcb"] <= base + 1e-15,
            "R4_union": lambda r: (r[f"{prefix}_absC_lcb"] > 1e-15) or (r[f"{prefix}_g_lcb"] > base + 1e-15),
            # pessimistic DR call: LCB of |C| > 0  (confident |C|>0)
            "DR_if_|C|_lcb>0": lambda r: r[f"{prefix}_absC_lcb"] > 1e-15,
            "DR_if_g_lcb>base": lambda r: r[f"{prefix}_g_lcb"] > base + 1e-15,
        }

    lines += ["", "## Routing rates (ETO-OK specificity on F1; DR-call power on residual)", ""]
    lines.append("| rule | weight | F1 ETO-OK% (want high) | resid DR-call% | R* DR-call% | SoftAND DR-call% |")
    lines.append("|---|---|---|---|---|---|")

    softand = by["F3_softand_g0.5"]
    for prefix, base in (("clip", base_clip), ("raw", base_raw)):
        rs = rules(prefix, base)
        # ETO-OK rules: R0, R2, R3 (rate of saying ETO-OK)
        # DR-call rules: not ETO / explicit DR
        eto_rules = ["R0_|Cz|<1.96", "R2_|C|_lcb==0", "R3_g_lcb<=base"]
        dr_rules = ["DR_if_|C|_lcb>0", "DR_if_g_lcb>base", "R4_union"]
        for name in eto_rules + dr_rules:
            pred = rs[name]
            if name.startswith("DR") or name == "R4_union":
                # report as DR-call rate
                f1_eto = 100 * (1.0 - _rate(f1, pred))  # specificity = 1 - false DR
                # wait: for DR rules, F1 "ETO-OK" = NOT calling DR
                f1_ok = 100 * (1.0 - _rate(f1, pred))
                resid_dr = 100 * _rate(resid, pred)
                rstar_dr = 100 * _rate(resid_hi, pred)
                sa_dr = 100 * _rate(softand, pred)
                lines.append(
                    f"| {name} | {prefix} | {f1_ok:.0f}% (1−falseDR) | {resid_dr:.0f}% | {rstar_dr:.0f}% | {sa_dr:.0f}% |"
                )
            else:
                f1_ok = 100 * _rate(f1, pred)
                # power = 1 - ETO-OK rate on residual
                resid_dr = 100 * (1.0 - _rate(resid, pred))
                rstar_dr = 100 * (1.0 - _rate(resid_hi, pred))
                sa_dr = 100 * (1.0 - _rate(softand, pred))
                lines.append(
                    f"| {name} (ETO-OK) | {prefix} | {f1_ok:.0f}% | {resid_dr:.0f}% power | {rstar_dr:.0f}% | {sa_dr:.0f}% |"
                )

    # F2/F3 orderings on g_lcb
    def mean_gl(cid, prefix):
        rs = by[cid]
        return float(np.mean([r[f"{prefix}_g_lcb"] for r in rs])) if rs else float("nan")

    lines += ["", "## Matched-B orderings on g_lcb (pessimistic ‖g‖)", ""]
    for prefix in ("clip", "raw"):
        g_r = mean_gl("F2_rstar_g1.0", prefix)
        g_st = mean_gl("F2_st_g0.5", prefix)
        g_rm = mean_gl("F3_rstar_g0.75", prefix)
        g_sa = mean_gl("F3_softand_g0.5", prefix)
        lines.append(
            f"- **{prefix} F2:** g_lcb R*={g_r:.4g} vs ST={g_st:.4g} → "
            f"{'PASS' if g_r > g_st else 'FAIL'}"
        )
        lines.append(
            f"- **{prefix} F3:** g_lcb R*={g_rm:.4g} vs SoftAND={g_sa:.4g} → "
            f"{'PASS' if g_rm > g_sa else 'FAIL'}"
        )

    # Spearman g_lcb vs D_DM
    lines += ["", "## Spearman(g_lcb, D_DM)", ""]
    for prefix in ("clip", "raw"):
        pairs = []
        for cid in ("F2_st_g0.5", "F2_rstar_g1.0", "F3_softand_g0.5", "F3_rstar_g0.75", "F1_g0_n100k"):
            for r in by[cid]:
                if np.isfinite(r[f"{prefix}_g_lcb"]) and np.isfinite(r["D_DM"]):
                    pairs.append((r[f"{prefix}_g_lcb"], r["D_DM"]))
        if len(pairs) >= 5:
            from scipy.stats import spearmanr
            a, b = zip(*pairs)
            rho, p = spearmanr(a, b)
            lines.append(f"- {prefix}: ρ={rho:.3f} (p={p:.3g}, n={len(pairs)})")

    lines += ["", f"Wrote `{OUT / 'usage_regime_g_pessimistic_long.csv'}`.", ""]
    return "\n".join(lines)


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--max-workers", type=int, default=6)
    args = ap.parse_args()
    want = set(args.cells) if args.cells else None
    cells = [c for c in CELLS if want is None or c[0] in want]
    jobs = [(*c, s) for c in cells for s in args.seeds]

    rows = []
    if args.max_workers <= 1:
        for j in jobs:
            print(f"... {j[0]} seed={j[-1]}", flush=True)
            rows.append(one_cell(*j))
    else:
        with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(one_cell, *j): j for j in jobs}
            for fut in as_completed(futs):
                j = futs[fut]
                rows.append(fut.result())
                print(f"done {j[0]} seed={j[-1]}", flush=True)

    rows.sort(key=lambda r: (r["cell_id"], r["seed"]))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "usage_regime_g_pessimistic_long.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows)
    (OUT / "usage_regime_g_pessimistic_SUMMARY.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
