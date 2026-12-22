#!/usr/bin/env python3
"""Recoverable signal on *biased* features + oracle bounds vs learned methods.

Answers: of the residual / truth we inject, how much can a linear or linear+mlp
policy class on ``our_x``/``our_a`` actually restore? Compare to method greedy CTR.

Writes under ``artifacts/full_study/misspec_experiment/recoverability/``:
  r2_phi.csv, oracles.csv, methods_vs_oracle.csv, RECOVERABILITY.md

Usage (docker):
  python artifacts/full_study/misspec_experiment/measure_recoverability.py
  python ... --quick   # fewer pairs / seeds / skip heavy mlp256 repair
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.special import expit

from models.models import CFModel, make_policy_transform
from training.class_oracles import class_oracles
from training.oracle_repair import (
    exact_values,
    fit_oracle,
    logger_values,
)
from training.trainer_trials import _cf_model_inputs, _policy_temperature
from utils.representation_bias import WorldConfig, build_world
from utils.seeding import derive_seed, seed_everything

ROOT = Path("artifacts/full_study")
OUT = Path("artifacts/full_study/misspec_experiment/recoverability")
EMB_DIR = Path("BPR/embeddings")

FAMILIES = [
    ("rstar", "R*", "s=1,m=4,psi=tanh"),
    ("softand", "SoftAND*", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2"),
    ("softthresh", "SoftThreshτ1.5", "m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2"),
]
GAMMAS = [0.0, 0.5, 1.0, 2.0, 10.0]
BIAS = "high"
METHODS = ("opc", "nll", "hybrid_seq_f0.5")


def ci(x, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(x.mean())
    if n == 1:
        return mean, mean, mean, 1
    se = float(x.std(ddof=1) / np.sqrt(n))
    t = float(stats.t.ppf(1 - alpha / 2, n - 1))
    return mean, mean - t * se, mean + t * se, n


def load_emb():
    return (
        np.load(EMB_DIR / "ml_user_factors.npy"),
        np.load(EMB_DIR / "ml_item_factors.npy"),
        np.load(EMB_DIR / "ml_item_bias.npy"),
    )


def sample_pairs(n_u, n_a, n_pairs, rng):
    return rng.integers(0, n_u, size=n_pairs), rng.integers(0, n_a, size=n_pairs)


def design_biased(our_x, our_a, users, actions):
    """Affine-bilinear design on biased vectors: [1,x] outer [1,a] flattened + 1."""
    x = our_x[users]
    a = our_a[actions]
    # include intercepts: features = outer( [1,x], [1,a] ) flattened
    x1 = np.concatenate([np.ones((len(users), 1), dtype=np.float64), x.astype(np.float64)], axis=1)
    a1 = np.concatenate([np.ones((len(actions), 1), dtype=np.float64), a.astype(np.float64)], axis=1)
    # (B, dx) * (B, da) -> (B, dx*da)
    feats = (x1[:, :, None] * a1[:, None, :]).reshape(len(users), -1)
    return feats


def r2_ols(y, X, train_frac=0.75, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_tr = int(train_frac * n)
    tr, te = idx[:n_tr], idx[n_tr:]
    # ridge-ish via pinv
    beta = np.linalg.pinv(X[tr], rcond=1e-6) @ y[tr]
    pred = X[te] @ beta
    ss_res = float(np.sum((y[te] - pred) ** 2))
    ss_tot = float(np.sum((y[te] - y[te].mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-300)


def r2_mlp_mse(y, our_x, our_a, users, actions, *, hidden=64, steps=1500, lr=3e-3, seed=0, device="cpu"):
    """Fit a small LinearPlusMLP-style score on biased emb to predict y (MSE); report test R²."""
    device = torch.device(device)
    seed_everything(seed)
    d = int(our_x.shape[1])
    # score = <Tx(x), Ta(a)> with linear+mlp transforms; train by MSE to y on pairs
    ux = torch.as_tensor(our_x, dtype=torch.float32, device=device)
    ia = torch.as_tensor(our_a, dtype=torch.float32, device=device)
    tu = make_policy_transform("linear+mlp", d, hidden=hidden).to(device)
    ta = make_policy_transform("linear+mlp", d, hidden=hidden).to(device)
    opt = torch.optim.Adam(list(tu.parameters()) + list(ta.parameters()), lr=lr)
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_tr = int(0.75 * n)
    tr, te = idx[:n_tr], idx[n_tr:]
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    u_t = torch.as_tensor(users, dtype=torch.long, device=device)
    a_t = torch.as_tensor(actions, dtype=torch.long, device=device)
    bs = 4096
    for step in range(steps):
        batch = tr[rng.integers(0, len(tr), size=min(bs, len(tr)))]
        # map through transforms: need embedding lookup by user/action id
        xu = tu(ux[u_t[batch]])
        aa = ta(ia[a_t[batch]])
        pred = (xu * aa).sum(dim=-1)
        loss = torch.nn.functional.mse_loss(pred, y_t[batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = []
        for s0 in range(0, len(te), bs):
            b = te[s0 : s0 + bs]
            xu = tu(ux[u_t[b]])
            aa = ta(ia[a_t[b]])
            pred.append((xu * aa).sum(dim=-1).cpu().numpy())
        pred = np.concatenate(pred)
        yy = y[te]
        ss_res = float(np.sum((yy - pred) ** 2))
        ss_tot = float(np.sum((yy - yy.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-300)


def build_cf_with_hidden(dataset, policy_transform: str, hidden: int, *, learn_scale: bool = True):
    cf_x, cf_a, cf_pop = _cf_model_inputs(dataset, dataset["our_x"], dataset["our_a"])
    d = int(dataset["emb_dim"])
    t = lambda z: torch.as_tensor(np.asarray(z, dtype=np.float32))
    model = CFModel(
        int(dataset["n_users"]),
        int(dataset["n_actions"]),
        d,
        initial_user_embeddings=t(cf_x),
        initial_actions_embeddings=t(cf_a),
        user_transform=make_policy_transform(policy_transform, d, hidden=hidden),
        action_transform=make_policy_transform(policy_transform, d, hidden=hidden),
        temperature=_policy_temperature(dataset),
        logit_scale=1.0,
        learn_logit_scale=learn_scale,
        **cf_pop,
    )
    for emb in (model.user_embeddings, model.actions_embeddings):
        emb.weight.requires_grad_(False)
    return model


def oracle_repair_hidden(
    dataset,
    *,
    policy_transform="linear",
    hidden=64,
    lrs=(1e-3, 3e-3, 1e-2),
    steps=2000,
    fit_users=15000,
    batch_users=2048,
    seed=0,
    device=None,
):
    """Best exact greedy over LRs for linear+scale class with given transform/hidden."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    best = None
    for lr in lrs:
        # reuse fit_oracle only for default hidden=64 linear+mlp; for custom hidden, inline
        seed_everything(derive_seed(seed, "oracle_repair_h", policy_transform, hidden, f"{lr:g}"))
        model = build_cf_with_hidden(dataset, policy_transform, hidden, learn_scale=True).to(device)
        model.train()
        prior = dataset.get("user_prior")
        if prior is None:
            prior = np.full(int(dataset["n_users"]), 1.0 / int(dataset["n_users"]))
        else:
            prior = np.asarray(prior, dtype=np.float64)
            prior = prior / prior.sum()
        rng = np.random.default_rng(derive_seed(seed, "oracle_repair_users_h", hidden))
        users = rng.choice(int(dataset["n_users"]), size=int(fit_users), p=prior)
        clean_items = torch.as_tensor(np.asarray(dataset["env"].emb_a), dtype=torch.float32, device=device)
        from training.oracle_repair import true_q_rows

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=float(lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps))
        order, pos = rng.permutation(len(users)), 0
        for step in range(int(steps)):
            if pos + batch_users > len(order):
                order, pos = rng.permutation(len(users)), 0
            batch = torch.as_tensor(users[order[pos : pos + batch_users]], device=device)
            pos += batch_users
            prob = model(batch)[:, :, 0]
            q = true_q_rows(dataset, batch, clean_items)
            loss = -(prob * q).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        vals = exact_values(dataset, model)
        row = {**vals, "lr": float(lr), "policy_transform": policy_transform, "hidden": int(hidden)}
        if best is None or row["greedy"] > best["greedy"]:
            best = row
    return best


def method_greedy_from_tag(tag: str, seeds) -> dict[str, dict[int, float]]:
    """method -> seed -> greedy."""
    run = ROOT / f"run_{tag}"
    out = {m: {} for m in METHODS}
    if not run.is_dir():
        return out
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        m = re.search(r"seed=(\d+)", sm.parent.name)
        if not m:
            continue
        seed = int(m.group(1))
        if seed not in seeds:
            continue
        df = pd.read_csv(sm)
        for _, r in df.iterrows():
            meth = str(r.get("method", ""))
            if meth not in METHODS:
                continue
            g = r.get("policy_rewards_greedy")
            if g is None or (isinstance(g, float) and not np.isfinite(g)):
                continue
            out[meth][seed] = float(g)
    return out


def cap_tag(short: str, g: float, hid: int) -> str:
    gtag = "0" if g == 0 else (str(g).rstrip("0").rstrip(".") if g != 0.5 else "0.5")
    if g == 0.5:
        gtag = "0.5"
    elif g == 1.0:
        gtag = "1"
    elif g == 10.0:
        gtag = "10"
    elif g == 2.0:
        gtag = "2"
    return f"nlres_cap_{short}_g{gtag}_mlp{hid}"


def grid_tag(kind: str, g: float) -> str:
    gtag = "0" if g == 0 else (str(int(g)) if g in (1.0, 2.0, 10.0) else str(g))
    if g == 0.5:
        gtag = "0.5"
    return f"nlres_grid_ml_{kind}_g{gtag}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(300, 310)))
    ap.add_argument("--gammas", type=float, nargs="+", default=GAMMAS)
    ap.add_argument("--n-pairs", type=int, default=200_000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-oracles", action="store_true")
    args = ap.parse_args()
    seeds = list(args.seeds)
    gammas = list(args.gammas)
    n_pairs = 80_000 if args.quick else int(args.n_pairs)
    mlp_steps = 800 if args.quick else 1500
    repair_steps = 1200 if args.quick else 2000
    OUT.mkdir(parents=True, exist_ok=True)

    X, A, item_bias = load_emb()
    r2_rows = []
    oracle_rows = []

    for kind, label, spec in FAMILIES:
        for g in gammas:
            for seed in seeds:
                print(f"world {label} γ={g} seed={seed}", flush=True)
                rk = "none" if g <= 0 else kind
                w = build_world(
                    X, A, BIAS, seed=seed, config=WorldConfig(), item_bias=item_bias,
                    residual_gamma=float(g), residual_kind=rk, residual_spec=spec,
                )
                env = w["env"]
                our_x = np.asarray(w["our_x"], dtype=np.float64)
                our_a = np.asarray(w["our_a"], dtype=np.float64)
                # drop pop column for design if present: emb_dim is taste dim
                d = int(w["emb_dim"])
                ox, oa = our_x[:, :d], our_a[:, :d]
                n_u, n_a = ox.shape[0], oa.shape[0]
                rng = np.random.default_rng(derive_seed(seed, "recoverability", "pairs"))
                users, actions = sample_pairs(n_u, n_a, n_pairs, rng)

                # targets
                if getattr(env, "residual_active", False) and g > 0:
                    phi = np.asarray(env._phi_pairs(users, actions), dtype=np.float64)
                else:
                    phi = np.zeros(n_pairs, dtype=np.float64)
                dots_clean = np.einsum(
                    "ij,ij->i",
                    np.asarray(env.emb_x, dtype=np.float64)[users],
                    np.asarray(env.emb_a, dtype=np.float64)[actions],
                    dtype=np.float64,
                )
                lin = float(env.scale) * dots_clean
                off = float(getattr(env, "offset_prime", env.offset))
                res = float(getattr(env, "gamma", 0.0) or 0.0) * float(getattr(env, "alpha", 1.0)) * phi
                logit = lin + off + res
                # biased bilinear score (what learner sees raw)
                dots_b = np.einsum("ij,ij->i", ox[users], oa[actions], dtype=np.float64)

                feats = design_biased(ox, oa, users, actions)
                r2_phi_lin = r2_ols(phi, feats, seed=seed) if g > 0 else float("nan")
                r2_res_lin = r2_ols(res, feats, seed=seed) if g > 0 else float("nan")
                r2_logit_lin = r2_ols(logit, feats, seed=seed)
                # also R² of clean linear on biased design (representation mismatch)
                r2_cleanlin_on_biased = r2_ols(lin, feats, seed=seed)

                r2_phi_mlp = r2_mlp = float("nan")
                if g > 0 and not args.quick:
                    r2_phi_mlp = r2_mlp_mse(
                        phi, ox, oa, users, actions, hidden=64, steps=mlp_steps, seed=seed, device=args.device,
                    )
                    r2_mlp = r2_mlp_mse(
                        logit, ox, oa, users, actions, hidden=64, steps=mlp_steps, seed=seed + 1, device=args.device,
                    )
                elif g > 0 and args.quick:
                    r2_phi_mlp = r2_mlp_mse(
                        phi, ox, oa, users, actions, hidden=64, steps=mlp_steps, seed=seed, device=args.device,
                    )

                world_meta = w.get("world") or {}
                r2_rows.append(
                    dict(
                        family=kind, family_label=label, gamma=float(g), seed=int(seed),
                        signal_kept=float(world_meta.get("signal_kept", float("nan"))),
                        r2_phi_lin_biased=r2_phi_lin,
                        r2_residual_lin_biased=r2_res_lin,
                        r2_logit_lin_biased=r2_logit_lin,
                        r2_clean_lin_on_biased=r2_cleanlin_on_biased,
                        r2_phi_mlp64_biased=r2_phi_mlp,
                        r2_logit_mlp64_biased=r2_mlp,
                        corr_phi_biased_dot=float(np.corrcoef(phi, dots_b)[0, 1]) if g > 0 else float("nan"),
                    )
                )

                if args.skip_oracles:
                    continue

                # class oracles (affine bilinear on biased features)
                print(f"  class_oracles…", flush=True)
                co = class_oracles(
                    w,
                    classes=("affine_bilinear",),
                    objectives=("value", "likelihood"),
                    seed=seed,
                    steps=2000 if not args.quick else 1000,
                    fit_users=15000 if not args.quick else 8000,
                )
                # co is list of dicts
                by = {(r["class"], r["objective"]): r for r in co}
                lv = logger_values(w)
                row = dict(
                    family=kind, family_label=label, gamma=float(g), seed=int(seed),
                    signal_kept=float(world_meta.get("signal_kept", float("nan"))),
                    logger_greedy=float(lv["greedy"]),
                    ceiling=float(lv["ceiling"]),
                    V_lin_value=float(by[("affine_bilinear", "value")]["greedy"]),
                    V_lin_lik=float(by[("affine_bilinear", "likelihood")]["greedy"]),
                )
                # oracle repair linear+scale + mlp
                print(f"  oracle_repair linear…", flush=True)
                # use stock fit for linear (hidden unused)
                from training.oracle_repair import oracle_repair as _or

                o_lin = _or(
                    w, classes=("linear+scale",), seed=seed, policy_transform="linear",
                    steps=repair_steps, fit_users=15000 if not args.quick else 8000, device=args.device,
                )
                row["V_repair_linear"] = float(o_lin["oracle_linear+scale_greedy"])
                print(f"  oracle_repair mlp64…", flush=True)
                o64 = oracle_repair_hidden(
                    w, policy_transform="linear+mlp", hidden=64, seed=seed,
                    steps=repair_steps, fit_users=15000 if not args.quick else 8000, device=args.device,
                )
                row["V_repair_mlp64"] = float(o64["greedy"])
                if not args.quick:
                    print(f"  oracle_repair mlp256…", flush=True)
                    o256 = oracle_repair_hidden(
                        w, policy_transform="linear+mlp", hidden=256, seed=seed,
                        steps=repair_steps, fit_users=15000 if not args.quick else 8000, device=args.device,
                    )
                    row["V_repair_mlp256"] = float(o256["greedy"])
                else:
                    row["V_repair_mlp256"] = float("nan")
                # Δ_proj style
                row["delta_proj_pt"] = 100.0 * (row["V_lin_value"] - row["V_lin_lik"])
                row["headroom_lin_pt"] = 100.0 * (row["V_lin_value"] - row["logger_greedy"])
                row["headroom_mlp64_pt"] = 100.0 * (row["V_repair_mlp64"] - row["logger_greedy"])
                row["headroom_ceil_pt"] = 100.0 * (row["ceiling"] - row["logger_greedy"])
                oracle_rows.append(row)

    r2_df = pd.DataFrame(r2_rows)
    r2_df.to_csv(OUT / "r2_phi.csv", index=False)
    if oracle_rows:
        odf = pd.DataFrame(oracle_rows)
        odf.to_csv(OUT / "oracles.csv", index=False)
    else:
        odf = pd.DataFrame()

    # methods vs oracle
    cmp_rows = []
    short = {"rstar": "rstar", "softand": "softand", "softthresh": "st15"}
    for kind, label, _ in FAMILIES:
        for g in gammas:
            # linear methods from grid
            gtag = grid_tag(kind, g)
            meth = method_greedy_from_tag(gtag, seeds)
            # capacity tags
            caps = {
                64: method_greedy_from_tag(cap_tag(short[kind], g, 64), seeds),
                256: method_greedy_from_tag(cap_tag(short[kind], g, 256), seeds),
            }
            sub = odf[(odf.family == kind) & (odf.gamma == g)] if not odf.empty else pd.DataFrame()
            for seed in seeds:
                base = dict(family=kind, family_label=label, gamma=float(g), seed=int(seed))
                if not sub.empty and (sub.seed == seed).any():
                    o = sub[sub.seed == seed].iloc[0]
                    base.update(
                        logger_greedy=float(o.logger_greedy),
                        ceiling=float(o.ceiling),
                        V_lin_value=float(o.V_lin_value),
                        V_lin_lik=float(o.V_lin_lik),
                        V_repair_linear=float(o.V_repair_linear),
                        V_repair_mlp64=float(o.V_repair_mlp64),
                        V_repair_mlp256=float(o.V_repair_mlp256),
                    )
                for m in METHODS:
                    if seed in meth[m]:
                        cmp_rows.append({**base, "capacity": "linear", "method": m, "greedy": meth[m][seed]})
                    for hid, cmap in caps.items():
                        if seed in cmap[m]:
                            cmp_rows.append(
                                {**base, "capacity": f"mlp{hid}", "method": m, "greedy": cmap[m][seed]}
                            )
    cdf = pd.DataFrame(cmp_rows)
    if not cdf.empty:
        # gaps to oracles when present
        for col, name in (
            ("V_lin_value", "gap_to_Vlin_pt"),
            ("V_repair_mlp64", "gap_to_mlp64_pt"),
            ("ceiling", "gap_to_ceil_pt"),
        ):
            if col in cdf.columns:
                cdf[name] = 100.0 * (cdf[col] - cdf["greedy"])
        cdf.to_csv(OUT / "methods_vs_oracle.csv", index=False)

    # markdown summary
    lines = [
        "# Recoverability — biased features vs residual dial",
        "",
        "What fraction of $\\phi$ / the true logit is linearly (or MLP) visible on **biased**",
        "`our_x`/`our_a`? How does that compare to class oracles and learned methods?",
        "",
        "## Signal kept (representation bias)",
        "",
    ]
    if not r2_df.empty:
        sk = r2_df.groupby(["family", "gamma"])["signal_kept"].mean()
        lines.append("| family | γ | mean signal_kept | mean $R^2_{\\mathrm{lin}}(\\phi\\mid$biased$)$ | mean $R^2_{\\mathrm{lin}}(\\ell\\mid$biased$)$ | mean $R^2$ clean-lin on biased |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for (fam, g), sub in r2_df.groupby(["family", "gamma"]):
            lines.append(
                f"| {fam} | {g} | {sub.signal_kept.mean():.3f} | "
                f"{sub.r2_phi_lin_biased.mean():.3f} | {sub.r2_logit_lin_biased.mean():.3f} | "
                f"{sub.r2_clean_lin_on_biased.mean():.3f} |"
            )
        lines.append("")
        lines.append("**Reading.** `signal_kept`≈0.5 is the locked high-bias cell. "
                     "$R^2(\\phi\\mid$biased$)$ is how much of the residual a bilinear map of "
                     "**learner** features can already see (⊥ was only w.r.t. clean embeddings). "
                     "$R^2$ of clean linear on biased features is the representation-mismatch floor.")
        lines.append("")
    if not odf.empty:
        lines.append("## Oracle bounds (greedy CTR)")
        lines.append("")
        lines.append("| family | γ | logger | $V_{\\mathrm{lin}}$ value | $V_{\\mathrm{lin}}$ lik | repair lin | repair mlp64 | ceiling | $\\Delta_{\\mathrm{proj}}$ pt |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for (fam, g), sub in odf.groupby(["family", "gamma"]):
            lines.append(
                f"| {fam} | {g} | {100*sub.logger_greedy.mean():.2f} | "
                f"{100*sub.V_lin_value.mean():.2f} | {100*sub.V_lin_lik.mean():.2f} | "
                f"{100*sub.V_repair_linear.mean():.2f} | {100*sub.V_repair_mlp64.mean():.2f} | "
                f"{100*sub.ceiling.mean():.2f} | {sub.delta_proj_pt.mean():.2f} |"
            )
        lines.append("")
        lines.append("**In words.** $V_{\\mathrm{lin}}$ value = best affine-bilinear ranking under true $q$ "
                     "(what the linear class can restore with perfect information). "
                     "Likelihood oracle = KL projection. Gap between them is $\\Delta_{\\mathrm{proj}}$. "
                     "Repair mlp64/256 = oracle ascent in the expanded policy class on biased vectors.")
        lines.append("")
    (OUT / "RECOVERABILITY.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
