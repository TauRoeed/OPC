#!/usr/bin/env python3
"""Compute locked flagship g = DR residual score at soft-ETO (PROTOCOL_LOCKED_usage_regime).

For each Paper A/B cell (seeds 320–329, bias=none):
  1. Rebuild nested logged pool (same seeds / sizes as paper_ab queue).
  2. Fit interaction LogisticRegression q̂ with 2-fold user cross-fit on train.
  3. Soft policy π = softmax(logit_q / τ) with τ = logger temperature.
  4. Residual score g = E[w (r−q̂) ∇_θ log π] in the action-feature subspace
     (context blocks cancel; see PROTOCOL).

Also joins Δ_ETO / D_DM from existing all_summary_metrics CSVs.

Writes:
  usage_regime_g_long.csv
  usage_regime_g_SUMMARY.md
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression

from models.models import RegressionModel
from training.trainer_trials import (
    LOGGED_RUN_IDX,
    _reward_action_context,
    build_regression_split_cache,
)
from utils.representation_bias import WorldConfig, build_world
from utils.seeding import derive_seed

ROOT = Path("artifacts/full_study")
OUT = ROOT / "misspec_experiment"
EMB = Path("BPR/embeddings")

SPECS = {
    "none": ("softand", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2"),  # γ=0 channel off
    "softand": ("softand", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2"),
    "softthresh": ("softthresh", "m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2"),
    "rstar": ("rstar", "s=1,m=4,psi=tanh,proj_tag=default,norm=v2"),
}

# (cell_id, family_key, gamma, N, run_tag for D_DM join)
CELLS = [
    ("F1_g0_n6250", "none", 0.0, 6250, "audit_g0_biasnone_nll_opc_dm"),
    ("F1_g0_n25k", "none", 0.0, 25000, "audit_g0_biasnone_nll_opc_dm"),
    ("F1_g0_n100k", "none", 0.0, 100000, "audit_g0_biasnone_nll_opc_dm"),
    ("F2_st_g0.5", "softthresh", 0.5, 100000, "struct_st15_g0.5_biasnone_nll_opc_dm"),
    ("F2_rstar_g1.0", "rstar", 1.0, 100000, "struct_rstar_v2_g1.0_biasnone_nll_opc_dm"),
    ("F3_softand_g0.5", "softand", 0.5, 100000, "nov_geom_softand_g0.5_biasnone"),
    ("F3_rstar_g0.75", "rstar", 0.75, 100000, "nov_geom_rstar_v2_g0.75_biasnone"),
]

SEEDS = list(range(320, 330))
VAL_SIZE = 20_000
REG_SIZE = 50_000
N_FOLDS = 2


def _mean_ci(xs: np.ndarray) -> tuple[float, float, float]:
    xs = np.asarray(xs, dtype=np.float64)
    xs = xs[np.isfinite(xs)]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(xs.mean())
    if n == 1:
        return m, m, m
    se = float(xs.std(ddof=1) / np.sqrt(n))
    # Student-t ~1.96 for n=10 ≈ 2.262; use 2.262 for n=10 else 1.96
    from math import sqrt
    try:
        from scipy.stats import t as student_t
        crit = float(student_t.ppf(0.975, n - 1))
    except Exception:
        crit = 1.96
    return m, m - crit * se, m + crit * se


def load_ml():
    return (
        np.load(EMB / "ml_user_factors.npy"),
        np.load(EMB / "ml_item_factors.npy"),
        np.load(EMB / "ml_item_bias.npy"),
    )


def build_dataset(seed: int, kind: str, spec: str, gamma: float) -> dict:
    X, A, ib = load_ml()
    rk = "none" if float(gamma) <= 0 else kind
    g = 0.0 if float(gamma) <= 0 else float(gamma)
    return build_world(
        X, A, "none", seed=int(seed), config=WorldConfig(), item_bias=ib,
        residual_gamma=g, residual_kind=rk, residual_spec=spec,
    )


def soft_mu_item(model: RegressionModel, user_ctx: np.ndarray, tau: float, action_chunk: int = 512):
    """E_π[item_emb] for each user row; π = softmax(logit_q / τ). Shape (n, d_a)."""
    ctx = np.asarray(user_ctx, dtype=np.float64)
    n = ctx.shape[0]
    ac = np.asarray(model.action_context, dtype=np.float64)
    n_a, d_a = ac.shape
    max_logit = np.full(n, -np.inf, dtype=np.float64)
    parts = model.linear_qhat_parts(0)
    if parts is None or parts[2] != "logistic":
        raise RuntimeError("need logistic linear_qhat_parts")
    w_context, action_scores, _, w_interaction = parts
    for a0 in range(0, n_a, action_chunk):
        a1 = min(n_a, a0 + action_chunk)
        logits = (ctx @ w_context)[:, None] + action_scores[None, a0:a1]
        if w_interaction is not None:
            logits += (ctx * w_interaction) @ ac[a0:a1].T
        max_logit = np.maximum(max_logit, logits.max(axis=1))
    Z = np.zeros(n, dtype=np.float64)
    mu = np.zeros((n, d_a), dtype=np.float64)
    inv_tau = 1.0 / max(float(tau), 1e-8)
    for a0 in range(0, n_a, action_chunk):
        a1 = min(n_a, a0 + action_chunk)
        logits = (ctx @ w_context)[:, None] + action_scores[None, a0:a1]
        if w_interaction is not None:
            logits += (ctx * w_interaction) @ ac[a0:a1].T
        w = np.exp((logits - max_logit[:, None]) * inv_tau)
        Z += w.sum(axis=1)
        mu += w @ ac[a0:a1]
    mu /= np.maximum(Z, 1e-300)[:, None]
    return mu


CLIP_M = 10.0  # match Paper A/B select-weights clip:10


def _ips_clip(pscore: np.ndarray) -> np.ndarray:
    w = 1.0 / np.maximum(np.asarray(pscore, dtype=np.float64), 1e-12)
    return np.minimum(w, CLIP_M)


def _contrib_block(users, x, a, r, pscore, q_row, mu_by_user, ac, inv_tau):
    """Per-row residual score contributions for held-out rows."""
    d_a = ac.shape[1]
    n = len(users)
    contrib = np.zeros((n, 2 * d_a), dtype=np.float64)
    w = _ips_clip(pscore)
    w_res = w * (r - q_row)
    for i in range(n):
        ui = int(users[i])
        delta = ac[int(a[i])] - mu_by_user[ui]
        scale = w_res[i] * inv_tau
        contrib[i, :d_a] = scale * delta
        contrib[i, d_a:] = scale * (x[i] * delta)
    return contrib, w_res


def residual_score_g_cf(dataset, train, seed: int, tau: float) -> dict:
    """U-stat / fold-split g: fit ETO on fold A, score residual+π on fold B (and swap)."""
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

    pieces = []
    w_pieces = []
    abs_resids = []
    users_c_parts = []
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
        first = {}
        xh = x[held_mask]
        for i, u in enumerate(held_users):
            ui = int(u)
            if ui not in first:
                first[ui] = xh[i]
        uniq_h = np.array(sorted(first.keys()), dtype=np.int64)
        U = np.stack([first[int(u)] for u in uniq_h], axis=0)
        mu = soft_mu_item(model, U, tau)
        mu_by = {int(u): mu[i] for i, u in enumerate(uniq_h)}
        contrib, w_res = _contrib_block(
            held_users, xh, a[held_mask], r[held_mask], pscore[held_mask], q_h, mu_by, ac, inv_tau,
        )
        pieces.append(contrib)
        w_pieces.append(w_res)
        abs_resids.append(np.abs(r[held_mask] - q_h))
        users_c_parts.append(held_users)

    contrib = np.concatenate(pieces, axis=0)
    w_signed = np.concatenate(w_pieces, axis=0)
    users_c = np.concatenate(users_c_parts)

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
    z = g_norm / se_norm if se_norm > 1e-12 else 0.0

    u_c = np.array([np.mean(v) for v in c_by_u.values()], dtype=np.float64)
    C = float(u_c.mean())
    C_se = float(u_c.std(ddof=1) / np.sqrt(len(u_c))) if len(u_c) > 1 else float("nan")
    C_z = C / C_se if C_se and C_se > 1e-12 else 0.0

    return {
        "g_norm": g_norm,
        "g_se": se_norm,
        "g_z": float(z),
        "g_ci_lo": g_norm - 1.96 * se_norm,
        "g_ci_hi": g_norm + 1.96 * se_norm,
        "C": C,
        "C_se": C_se,
        "C_z": float(C_z),
        "n_rows": int(contrib.shape[0]),
        "n_users": int(n_u),
        "mean_abs_resid": float(np.mean(np.concatenate(abs_resids))),
        "mean_w_abs": float(np.mean(np.abs(w_signed))),
    }


def join_gaps(run_tag: str, seed: int, train_size: int) -> dict:
    """Pull greedy CTR gaps from existing study CSV if present."""
    run_dir = ROOT / f"run_{run_tag}"
    csv_path = run_dir / "all_summary_metrics.csv"
    out = {"D": np.nan, "D_DM": np.nan, "Delta_ETO": np.nan,
           "V_nll": np.nan, "V_opc": np.nan, "V_dm": np.nan}
    if not csv_path.exists():
        return out
    by = defaultdict(list)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if int(float(row["seed"])) != int(seed):
                continue
            if int(float(row["train_size"])) != int(train_size):
                continue
            method = row.get("method") or row.get("policy_loss")
            v = float(row["policy_rewards_greedy"])
            by[method].append(v)
    def mean(m):
        return float(np.mean(by[m])) if by.get(m) else float("nan")
    vn, vo, vd = mean("nll"), mean("opc"), mean("dm")
    out.update(V_nll=vn, V_opc=vo, V_dm=vd)
    out["D"] = (vo - vn) * 100.0 if np.isfinite(vo) and np.isfinite(vn) else float("nan")
    out["D_DM"] = (vo - vd) * 100.0 if np.isfinite(vo) and np.isfinite(vd) else float("nan")
    out["Delta_ETO"] = (vd - vn) * 100.0 if np.isfinite(vd) and np.isfinite(vn) else float("nan")
    return out


def one_cell(cell_id, family_key, gamma, n, run_tag, seed) -> dict:
    kind, spec = SPECS[family_key]
    dataset = build_dataset(seed, kind, spec, gamma)
    # N_max=100k so nested prefixes match Paper A/B CRN (even when evaluating 6.25k/25k).
    cache = build_regression_split_cache(
        dataset,
        [6250, 25000, 100000],
        val_size=VAL_SIZE,
        regression_size=REG_SIZE,
        nested_train_prefixes=True,
        condition_seed=int(seed),
    )
    bundle = cache[(int(n), LOGGED_RUN_IDX)]
    train = bundle["train_data"]
    tau = float(dataset.get("policy_temperature", 1.0))
    score = residual_score_g_cf(dataset, train, seed, tau)
    gaps = join_gaps(run_tag, seed, n)
    # Absolute null on ‖g‖ is noisy (propensity geometry); use |C_z|<1.96 for ETO-OK.
    # ‖g‖ remains the ranking dial across matched-B cells.
    null_covers = 1.0 if abs(float(score.get("C_z", 99))) < 1.96 else 0.0
    return dict(
        cell_id=cell_id, family=family_key, gamma=float(gamma), train_size=int(n),
        seed=int(seed), run_tag=run_tag, tau=tau, **score, **gaps,
        null_covers=null_covers,
        route_ETO_OK=float(null_covers),
    )


def summarize(rows: list[dict]) -> str:
    lines = [
        "# Usage-regime g summary",
        "",
        "Flagship: ||g|| = DR residual score at soft-ETO (locked protocol).",
        "Gaps D, D_DM, Delta_ETO from existing Paper A/B CSVs (pp).",
        "ETO-OK when |C_z|<1.96 (DM over-optimism null). ||g|| ranks matched-B cells.",
        "",
    ]
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r["cell_id"]].append(r)

    lines.append("| cell | γ | N | mean ||g|| | mean g_z | mean C | mean C_z | null% | D_DM | Δ_ETO |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    cell_stats = {}
    for cell_id, _, gamma, n, _ in CELLS:
        rs = by_cell[cell_id]
        if not rs:
            continue
        gn = np.array([r["g_norm"] for r in rs], dtype=np.float64)
        gz = np.array([r["g_z"] for r in rs], dtype=np.float64)
        c = np.array([r.get("C", np.nan) for r in rs], dtype=np.float64)
        cz = np.array([r.get("C_z", np.nan) for r in rs], dtype=np.float64)
        m, lo, hi = _mean_ci(gn)
        mz, _, _ = _mean_ci(gz)
        mc, _, _ = _mean_ci(c)
        mcz, _, _ = _mean_ci(cz)
        null = float(np.mean([r["null_covers"] for r in rs]))
        ddm = float(np.nanmean([r["D_DM"] for r in rs]))
        deto = float(np.nanmean([r["Delta_ETO"] for r in rs]))
        cell_stats[cell_id] = dict(g=m, z=mz, c=mc, cz=mcz, ddm=ddm, gamma=gamma, n=n)
        lines.append(
            f"| {cell_id} | {gamma:g} | {n} | {m:.4g} [{lo:.4g},{hi:.4g}] | {mz:.2f} | "
            f"{mc:+.4g} | {mcz:.2f} | {100*null:.0f}% | {ddm:+.2f} | {deto:+.2f} |"
        )

    # Falsification checks
    lines += ["", "## Falsification", ""]
    f1_25 = cell_stats.get("F1_g0_n25k", {})
    f1_100 = cell_stats.get("F1_g0_n100k", {})
    f1_ok = (f1_25.get("g", 1) < f1_25.get("g", 0) + 1e9)  # placeholder
    # F1: null cover at 25k/100k — recompute from rows
    for cid in ("F1_g0_n25k", "F1_g0_n100k"):
        rs = by_cell[cid]
        cover = float(np.mean([r["null_covers"] for r in rs])) if rs else float("nan")
        lines.append(f"- **F1** `{cid}` null-cover={100*cover:.0f}% (want ≥90% for soft pass; ≥70% early smoke)")
    g_r = cell_stats.get("F2_rstar_g1.0", {}).get("g", float("nan"))
    g_st = cell_stats.get("F2_st_g0.5", {}).get("g", float("nan"))
    c_r = cell_stats.get("F2_rstar_g1.0", {}).get("c", float("nan"))
    c_st = cell_stats.get("F2_st_g0.5", {}).get("c", float("nan"))
    lines.append(
        f"- **F2** ‖g‖ R*={g_r:.4g} vs ST={g_st:.4g} → {'PASS' if g_r > g_st else 'FAIL'}; "
        f"C R*={c_r:+.4g} vs ST={c_st:+.4g} (more negative = more DR need)"
    )
    g_rm = cell_stats.get("F3_rstar_g0.75", {}).get("g", float("nan"))
    g_sa = cell_stats.get("F3_softand_g0.5", {}).get("g", float("nan"))
    c_rm = cell_stats.get("F3_rstar_g0.75", {}).get("c", float("nan"))
    c_sa = cell_stats.get("F3_softand_g0.5", {}).get("c", float("nan"))
    lines.append(
        f"- **F3** ‖g‖ R*={g_rm:.4g} vs SoftAND={g_sa:.4g} → {'PASS' if g_rm > g_sa else 'FAIL'}; "
        f"C R*={c_rm:+.4g} vs SoftAND={c_sa:+.4g}"
    )

    # Spearman across residual cells
    pairs = []
    for cid in ("F2_st_g0.5", "F2_rstar_g1.0", "F3_softand_g0.5", "F3_rstar_g0.75",
                "F1_g0_n100k"):
        for r in by_cell[cid]:
            if np.isfinite(r["g_norm"]) and np.isfinite(r["D_DM"]):
                pairs.append((r["g_norm"], r["D_DM"]))
    if len(pairs) >= 5:
        from scipy.stats import spearmanr
        a, b = zip(*pairs)
        rho, p = spearmanr(a, b)
        lines.append(f"- Spearman(‖g‖, D_DM) over residual+γ0@100k seed-rows: ρ={rho:.3f} (p={p:.3g})")

    lines += ["", f"Wrote `{OUT / 'usage_regime_g_long.csv'}`.", ""]
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args()
    want = set(args.cells) if args.cells else None
    cells = [c for c in CELLS if want is None or c[0] in want]

    jobs = []
    for cell in cells:
        for seed in args.seeds:
            jobs.append((*cell, seed))

    rows = []
    # sequential is safer for memory; parallel via processes if requested
    if args.max_workers <= 1:
        for j in jobs:
            print(f"... {j[0]} seed={j[-1]}", flush=True)
            rows.append(one_cell(*j))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(one_cell, *j): j for j in jobs}
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    rows.append(fut.result())
                    print(f"done {j[0]} seed={j[-1]} ‖g‖={rows[-1]['g_norm']:.4g}", flush=True)
                except Exception as e:
                    print(f"FAIL {j}: {e}", flush=True)
                    raise

    rows.sort(key=lambda r: (r["cell_id"], r["seed"]))
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "usage_regime_g_long.csv"
    fields = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows)
    (OUT / "usage_regime_g_SUMMARY.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
