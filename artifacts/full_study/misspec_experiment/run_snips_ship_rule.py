#!/usr/bin/env python3
"""End-to-end: ship by held-out SNIPS among {nll, opc, dm} on Paper A/B cells.

For each locked cell/seed/N:
  1. Rebuild nested logged data (CRN with Paper A/B).
  2. Read winning HPO params from existing *_trials.csv.
  3. Retrain that one config (same loss family as the arm).
  4. On held-out val: SNIPS (clip:10) + DR + true greedy CTR.
  5. Compare selectors: SNIPS / DR / always-DM / always-OPC / oracle(true CTR).

Writes:
  snips_ship_rule_long.csv
  snips_ship_rule_SUMMARY.md
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.models import CFModel, make_policy_transform
from training.trainer_trials import (
    LOGGED_RUN_IDX,
    _build_cf_dataset,
    _policy_greedy_reward_from_embeddings,
    _policy_temperature,
    _batched_pi_at_logged_actions,
    _policy_loss_from_name,
    build_regression_split_cache,
    fit_shared_regression_bundle,
    _scores_lookup_from_bundle,
    CrossFitScoresLookup,
)
from training.run_full_study import _crossfit_bundles
from training.training_utils import train
from utils.representation_bias import WorldConfig, build_world
from utils.seeding import derive_seed, seed_everything
from utils.simulation_utils import collate_prebatched

ROOT = Path("artifacts/full_study")
OUT = ROOT / "misspec_experiment"
EMB = Path("BPR/embeddings")

SPECS = {
    "none": ("softand", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2"),
    "softand": ("softand", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2"),
    "softthresh": ("softthresh", "m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2"),
    "rstar": ("rstar", "s=1,m=4,psi=tanh,proj_tag=default,norm=v2"),
}

# (cell_id, family_key, gamma, n, run_tag, bias, seeds)
# Paper A/B SoftAND panel is bias=none (DM/OPC duel). N*-panel is bias=high
# (nlres_p1) where study HPO often crowns NLL — needed so the confusion matrix
# has a non-empty NLL-oracle row before declaring ship-by-SNIPS.
CELLS = [
    ("F1_g0_n6250", "none", 0.0, 6250, "audit_g0_biasnone_nll_opc_dm", "none", list(range(320, 330))),
    ("F1_g0_n25k", "none", 0.0, 25000, "audit_g0_biasnone_nll_opc_dm", "none", list(range(320, 330))),
    ("F1_g0_n100k", "none", 0.0, 100000, "audit_g0_biasnone_nll_opc_dm", "none", list(range(320, 330))),
    ("F2_st_g0.5", "softthresh", 0.5, 100000, "struct_st15_g0.5_biasnone_nll_opc_dm", "none", list(range(320, 330))),
    ("F2_rstar_g1.0", "rstar", 1.0, 100000, "struct_rstar_v2_g1.0_biasnone_nll_opc_dm", "none", list(range(320, 330))),
    ("F3_softand_g0.5", "softand", 0.5, 100000, "nov_geom_softand_g0.5_biasnone", "none", list(range(320, 330))),
    ("F3_rstar_g0.75", "rstar", 0.75, 100000, "nov_geom_rstar_v2_g0.75_biasnone", "none", list(range(320, 330))),
    ("N1_high_g0", "none", 0.0, 100000, "nlres_p1_softand_g0", "high", list(range(310, 320))),
    ("N2_high_sa_g0.5", "softand", 0.5, 100000, "nlres_p1_softand_g0.5", "high", list(range(310, 320))),
    ("N3_high_st_g0.5", "softthresh", 0.5, 100000, "nlres_p1_st15_g0.5", "high", list(range(310, 320))),
    ("N4_high_rstar_g0", "none", 0.0, 100000, "nlres_p1_rstar_g0", "high", list(range(300, 310))),
    ("N5_high_rstar_g0.5", "rstar", 0.5, 100000, "nlres_p1_rstar_g0.5", "high", list(range(300, 310))),
]
SEEDS = list(range(320, 330))  # default CLI seeds; per-cell seeds override when --use-cell-seeds
METHODS = ("nll", "opc", "dm")
CLIP_M = 10.0
# Greedy-π SNIPS clip ladder (None = unclipped). Softmax SNIPS stays at CLIP_M.
GREEDY_CLIPS = (1.0, 2.0, 5.0, 10.0, None)
VAL_SIZE = 20_000
REG_SIZE = 50_000


def _clip_tag(clip: float | None) -> str:
    return "inf" if clip is None else (str(int(clip)) if float(clip) == int(clip) else str(clip))


def build_dataset(seed: int, kind: str, spec: str, gamma: float, bias: str = "none") -> dict:
    X = np.load(EMB / "ml_user_factors.npy")
    A = np.load(EMB / "ml_item_factors.npy")
    ib = np.load(EMB / "ml_item_bias.npy")
    rk = "none" if float(gamma) <= 0 else kind
    g = 0.0 if float(gamma) <= 0 else float(gamma)
    return build_world(
        X, A, str(bias), seed=int(seed), config=WorldConfig(), item_bias=ib,
        residual_gamma=g, residual_kind=rk, residual_spec=spec,
    )


def find_run_dir(run_tag: str, seed: int) -> Path:
    parent = ROOT / f"run_{run_tag}"
    hits = sorted(parent.glob(f"dataset=*__seed={seed}__*"))
    if not hits:
        raise FileNotFoundError(f"no run dir for tag={run_tag} seed={seed} under {parent}")
    return hits[0]


def load_best_params(run_dir: Path, method: str, train_size: int) -> dict:
    """Best HPO row for ``train_size``; if that N was not swept, reuse best at largest available N."""
    path = run_dir / f"{method}_trials.csv"
    all_rows = list(csv.DictReader(path.open()))
    best = [
        r for r in all_rows
        if str(r.get("is_best_in_run", "")).lower() in ("true", "1")
    ]
    if not best:
        raise RuntimeError(f"no best trial in {path}")
    exact = [r for r in best if int(float(r["train_size"])) == int(train_size)]
    if exact:
        r = exact[0]
        hpo_n = int(train_size)
    else:
        # Paper A/B slim sweeps locked HPO at N=100k only; reuse those knobs at smaller N.
        r = max(best, key=lambda x: int(float(x["train_size"])))
        hpo_n = int(float(r["train_size"]))
    return dict(
        lr=float(r["param_lr"]),
        num_epochs=int(float(r["param_num_epochs"])),
        batch_size=int(float(r["param_batch_size"])),
        lr_decay=float(r["param_lr_decay"]),
        policy_loss=str(r["param_policy_loss"]),
        study_greedy=float(r["actual_reward_greedy"]),
        study_value=float(r["value"]),
        trial_number=int(float(r["trial_number"])),
        hpo_train_size=hpo_n,
    )


def train_arm(
    dataset, train_data, scores_t, params: dict, seed: int, method: str,
    device: torch.device, *, train_size: int,
):
    # Match study trial CRN: random sampler + paired_arms ⇒ seed_label="opc" for nll/opc/dm.
    seed_everything(derive_seed(seed, "opc", int(train_size), "trial", int(params["trial_number"])))
    our_x = np.asarray(dataset["our_x"], dtype=np.float32)
    our_a = np.asarray(dataset["our_a"], dtype=np.float32)
    n_users, emb_dim = our_x.shape
    n_actions = int(dataset["n_actions"])
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)
    loss_name = str(params["policy_loss"]).lower()
    # Study arm knobs (run_full_study): NLL learns click bias; DM/OPC do not.
    learn_click = loss_name == "nll" or str(method).lower() == "nll"
    click_b0 = 0.0
    if learn_click:
        rate = float(np.clip(np.mean(np.asarray(train_data["r"], dtype=np.float64)), 1e-4, 1.0 - 1e-4))
        click_b0 = float(np.log(rate / (1.0 - rate)))
    model = CFModel(
        n_users, n_actions, emb_dim,
        initial_user_embeddings=T(our_x),
        initial_actions_embeddings=T(our_a),
        user_transform=make_policy_transform("linear", emb_dim),
        action_transform=make_policy_transform("linear", emb_dim),
        temperature=_policy_temperature(dataset),
        logit_scale=1.0,
        learn_logit_scale=True,
        learn_click_bias=learn_click,
        click_bias=click_b0,
    ).to(device)
    cf_dataset = _build_cf_dataset(train_data=train_data, original_policy_prob=None, propensity_mode="logged")
    loader = DataLoader(
        cf_dataset, batch_size=int(params["batch_size"]), shuffle=True,
        collate_fn=collate_prebatched, num_workers=0,
    )
    criterion = _policy_loss_from_name(
        loss_name, use_log_trick=False, propensity_mode="logged", train_weights="none", sn_scope="batch",
    )
    train(
        model, loader, scores_t,
        criterion=criterion,
        num_epochs=int(params["num_epochs"]),
        lr=float(params["lr"]),
        lr_decay=float(params["lr_decay"]),
        device=str(device),
        weight_decay=0.0,
    )
    model.eval()
    trial_x, trial_a = model.get_params()
    return (
        trial_x.detach().cpu().numpy().astype(np.float32),
        trial_a.detach().cpu().numpy().astype(np.float32),
    )


def snips_and_ips(pi_at_a: np.ndarray, pscore: np.ndarray, reward: np.ndarray, clip: float | None):
    """Returns snips, ips, w diagnostics, and ESS=(∑w)²/∑w² (Owen; OPE weight diagnostic)."""
    w = pi_at_a / np.maximum(pscore, 1e-12)
    if clip is not None:
        w = np.minimum(w, float(clip))
    sw = float(w.sum())
    snips = float((w * reward).sum() / sw) if sw > 0 else float("nan")
    ips = float(np.mean(w * reward))
    w2 = float(np.dot(w, w))
    ess = float((sw * sw) / w2) if w2 > 0 else 0.0
    n = max(len(w), 1)
    return dict(
        snips=snips, ips=ips,
        w_p50=float(np.median(w)), w_p99=float(np.quantile(w, 0.99)), w_max=float(w.max()),
        w_sum=sw, w_mean=float(np.mean(w)),
        ess=ess, ess_frac=ess / n, n=n,
    )


def greedy_pi_at_logged(ux, ua, users, actions, chunk_size: int = 4096) -> np.ndarray:
    """Deterministic greedy π: 1 on rows where logged a == argmax_a' score(u,a'), else 0."""
    users = np.asarray(users, dtype=np.int64).reshape(-1)
    actions = np.asarray(actions, dtype=np.int64).reshape(-1)
    xw = np.asarray(ux, dtype=np.float32)
    aw = np.asarray(ua, dtype=np.float32)
    out = np.zeros(len(users), dtype=np.float64)
    for s in range(0, len(users), chunk_size):
        e = min(len(users), s + chunk_size)
        scores = xw[users[s:e]] @ aw.T
        greedy = scores.argmax(axis=1)
        out[s:e] = (greedy == actions[s:e]).astype(np.float64)
    return out


def ope_arm(dataset, val_data, ux, ua, q_model_predict_pairs, clip=CLIP_M):
    """Softmax SNIPS (clip) + greedy-π SNIPS at several clips, with ESS / mean-w gates."""
    users = np.asarray(val_data["x_idx"], dtype=np.int64)
    actions = np.asarray(val_data["a"], dtype=np.int64)
    rewards = np.asarray(val_data["r"], dtype=np.float64)
    pscore = np.asarray(val_data["pscore"], dtype=np.float64)
    pi = _batched_pi_at_logged_actions(
        ux, ua, users, actions, policy_temperature=_policy_temperature(dataset),
    )
    soft = snips_and_ips(pi, pscore, rewards, clip)
    pi_g = greedy_pi_at_logged(ux, ua, users, actions)
    greedy_by_clip = {}
    for c in GREEDY_CLIPS:
        tag = _clip_tag(c)
        greedy_by_clip[tag] = snips_and_ips(pi_g, pscore, rewards, c)
    g10 = greedy_by_clip["10"]
    ginf = greedy_by_clip["inf"]
    q = np.asarray(q_model_predict_pairs(val_data["x"], actions), dtype=np.float64)
    w = pi / np.maximum(pscore, 1e-12)
    if clip is not None:
        w = np.minimum(w, float(clip))
    dr_resid = float(np.mean(w * (rewards - q)))
    # Greedy DR residual on matched support (logged DR correction under greedy π)
    w_g = pi_g / np.maximum(pscore, 1e-12)
    dr_greedy_resid = float(np.mean(w_g * (rewards - q)))
    true_greedy = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
    return dict(
        snips=soft["snips"], ips=soft["ips"],
        soft=soft,
        snips_greedy=g10["snips"], ips_greedy=g10["ips"],
        greedy_by_clip=greedy_by_clip,
        greedy_match_frac=float(pi_g.mean()),
        greedy_ess=float(ginf["ess"]), greedy_ess_frac=float(ginf["ess_frac"]),
        greedy_w_mean=float(ginf["w_mean"]),
        dr_resid=dr_resid, dr_greedy_resid=dr_greedy_resid,
        true_greedy=true_greedy,
        w_p50=soft["w_p50"], w_p99=soft["w_p99"], w_max=soft["w_max"],
        gw_p50=g10["w_p50"], gw_p99=g10["w_p99"], gw_max=g10["w_max"],
    )


def one_cell(cell_id, family_key, gamma, n, run_tag, bias, seed, device: str):
    kind, spec = SPECS[family_key]
    dataset = build_dataset(seed, kind, spec, gamma, bias=bias)
    cache = build_regression_split_cache(
        dataset, [6250, 25000, 100000],
        val_size=VAL_SIZE, regression_size=REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    bundle = cache[(int(n), LOGGED_RUN_IDX)]
    train_data, val_data = bundle["train_data"], bundle["val_data"]

    # q_hat on train (reward_data=train) + 5-fold crossfit scores for DR/DM losses
    q_bundle = fit_shared_regression_bundle(
        dataset, train_data, reward_model="regression", reward_features="interaction",
    )
    user_fold = np.random.default_rng(derive_seed(seed, "crossfit", "user_fold")).integers(
        0, 5, int(dataset["n_users"])
    )
    fold_bundles = _crossfit_bundles(
        dataset, train_data, user_fold, 5,
        reward_model="regression", reward_features="interaction",
    )
    device_t = torch.device(device)
    shared_scores = _scores_lookup_from_bundle(q_bundle, device_t)
    scores_t = CrossFitScoresLookup(
        [_scores_lookup_from_bundle(b, device_t) for b in fold_bundles],
        user_fold, shared_scores,
    )
    q_model = q_bundle["regression_model"]

    run_dir = find_run_dir(run_tag, seed)
    out = dict(
        cell_id=cell_id, family=family_key, bias=str(bias),
        gamma=float(gamma), train_size=int(n), seed=int(seed),
    )
    metrics = {}
    for method in METHODS:
        params = load_best_params(run_dir, method, n)
        ux, ua = train_arm(
            dataset, train_data, scores_t, params, seed, method, device_t, train_size=int(n),
        )
        m = ope_arm(dataset, val_data, ux, ua, q_model.predict_pairs, clip=CLIP_M)
        metrics[method] = m
        out[f"{method}_snips"] = m["snips"]
        out[f"{method}_snips_g"] = m["snips_greedy"]
        out[f"{method}_ips"] = m["ips"]
        out[f"{method}_true"] = m["true_greedy"]
        out[f"{method}_study_true"] = params["study_greedy"]
        out[f"{method}_w_p99"] = m["w_p99"]
        out[f"{method}_gmatch"] = m["greedy_match_frac"]
        out[f"{method}_gess"] = m["greedy_ess"]
        out[f"{method}_gess_frac"] = m["greedy_ess_frac"]
        out[f"{method}_gw_mean"] = m["greedy_w_mean"]
        out[f"{method}_soft_ess_frac"] = m["soft"]["ess_frac"]
        for tag, gd in m["greedy_by_clip"].items():
            out[f"{method}_snips_g{tag}"] = gd["snips"]
            out[f"{method}_gess_frac_{tag}"] = gd["ess_frac"]

    # selectors
    def pick(score_key):
        return max(METHODS, key=lambda m: metrics[m][score_key])

    def pick_greedy_clip(tag: str):
        return max(METHODS, key=lambda m: metrics[m]["greedy_by_clip"][tag]["snips"])

    oracle = pick("true_greedy")
    snips_pick = pick("snips")
    snips_g_pick = pick("snips_greedy")
    ips_pick = pick("ips")
    always_dm, always_opc, always_nll = "dm", "opc", "nll"

    def regret(choice):
        return (metrics[oracle]["true_greedy"] - metrics[choice]["true_greedy"]) * 100.0

    out.update(
        oracle=oracle,
        snips_pick=snips_pick,
        snips_g_pick=snips_g_pick,
        ips_pick=ips_pick,
        snips_match=int(snips_pick == oracle),
        snips_g_match=int(snips_g_pick == oracle),
        ips_match=int(ips_pick == oracle),
        always_dm_match=int(always_dm == oracle),
        always_opc_match=int(always_opc == oracle),
        always_nll_match=int(always_nll == oracle),
        regret_snips_pp=regret(snips_pick),
        regret_snips_g_pp=regret(snips_g_pick),
        regret_ips_pp=regret(ips_pick),
        regret_always_dm_pp=regret(always_dm),
        regret_always_opc_pp=regret(always_opc),
        regret_always_nll_pp=regret(always_nll),
        oracle_true=metrics[oracle]["true_greedy"],
    )
    for c in GREEDY_CLIPS:
        tag = _clip_tag(c)
        choice = pick_greedy_clip(tag)
        out[f"snips_g{tag}_pick"] = choice
        out[f"snips_g{tag}_match"] = int(choice == oracle)
        out[f"regret_snips_g{tag}_pp"] = regret(choice)

    # ---- Literature-style gates (Owen ESS; overlap/match; switch; pessimistic LCB) ----
    def _record(name: str, choice: str):
        out[f"{name}_pick"] = choice
        out[f"{name}_match"] = int(choice == oracle)
        out[f"regret_{name}_pp"] = regret(choice)

    # G1: ESS-eligible on unclipped greedy (τ = ESS/N)
    for tau in (0.01, 0.02, 0.05, 0.10, 0.15):
        elig = [m for m in METHODS if metrics[m]["greedy_ess_frac"] >= tau]
        choice = (
            max(elig, key=lambda m: metrics[m]["greedy_by_clip"]["inf"]["snips"])
            if elig else snips_pick
        )
        _record(f"gate_ess{str(tau).replace('.', '')}", choice)

    # G2: match-frac eligible (coverage for deterministic greedy)
    for tau in (0.05, 0.10, 0.15, 0.20):
        elig = [m for m in METHODS if metrics[m]["greedy_match_frac"] >= tau]
        choice = (
            max(elig, key=lambda m: metrics[m]["greedy_by_clip"]["inf"]["snips"])
            if elig else snips_pick
        )
        _record(f"gate_match{str(tau).replace('.', '')}", choice)

    # G3: global switch — trust greedy-inf winner only if its ESS/N ≥ τ else soft
    for tau in (0.01, 0.02, 0.05, 0.10):
        gw = pick_greedy_clip("inf")
        choice = gw if metrics[gw]["greedy_ess_frac"] >= tau else snips_pick
        _record(f"gate_switch_ess{str(tau).replace('.', '')}", choice)

    # G4: per-arm hybrid — arm uses greedy-inf if ESS/N≥τ else soft; then argmax
    for tau in (0.01, 0.02, 0.05, 0.10):
        scores = {
            m: (
                metrics[m]["greedy_by_clip"]["inf"]["snips"]
                if metrics[m]["greedy_ess_frac"] >= tau
                else metrics[m]["snips"]
            )
            for m in METHODS
        }
        _record(f"gate_hybrid_ess{str(tau).replace('.', '')}", max(METHODS, key=lambda m: scores[m]))

    # G5: pessimistic LCB on unclipped greedy: V̂ - c/√ESS
    for c_lcb in (0.5, 1.0, 2.0, 5.0):
        def lcb(m, c=c_lcb):
            ess = max(metrics[m]["greedy_ess"], 1.0)
            return metrics[m]["greedy_by_clip"]["inf"]["snips"] - c / math.sqrt(ess)
        _record(f"gate_lcb{str(c_lcb).replace('.', '')}", max(METHODS, key=lcb))

    # G6: mean-weight coverage gate (E[w] under logging ≈ overlap mass)
    for mu in (0.05, 0.10, 0.20, 0.50):
        elig = [m for m in METHODS if metrics[m]["greedy_w_mean"] >= mu]
        choice = (
            max(elig, key=lambda m: metrics[m]["greedy_by_clip"]["inf"]["snips"])
            if elig else snips_pick
        )
        _record(f"gate_wmean{str(mu).replace('.', '')}", choice)

    return out


def summarize(rows: list[dict]) -> str:
    lines = [
        "# SNIPS ship-rule results",
        "",
        "Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).",
        "Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).",
        "Oracle = argmax true greedy CTR of retrained policies.",
        "",
    ]
    by = defaultdict(list)
    for r in rows:
        by[r["cell_id"]].append(r)

    lines.append(
        "| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | "
        "regret soft | greedy-SNIPS | NLL | DM | OPC |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    all_rows = rows
    cell_order = [c[0] for c in CELLS] + [c for c in by if c not in {x[0] for x in CELLS}]
    for cell_id in cell_order:
        rs = by.get(cell_id) or []
        if not rs:
            continue
        bias = rs[0].get("bias", "?")
        lines.append(
            "| {c} | {b} | {sh:.0f}% | {gh:.0f}% | {nl:.0f}% | {dm:.0f}% | {op:.0f}% | "
            "{rsn:+.2f} | {rsg:+.2f} | {rnl:+.2f} | {rdm:+.2f} | {rop:+.2f} |".format(
                c=cell_id, b=bias,
                sh=100 * np.mean([r["snips_match"] for r in rs]),
                gh=100 * np.mean([r["snips_g_match"] for r in rs]),
                nl=100 * np.mean([r["always_nll_match"] for r in rs]),
                dm=100 * np.mean([r["always_dm_match"] for r in rs]),
                op=100 * np.mean([r["always_opc_match"] for r in rs]),
                rsn=float(np.mean([r["regret_snips_pp"] for r in rs])),
                rsg=float(np.mean([r["regret_snips_g_pp"] for r in rs])),
                rnl=float(np.mean([r["regret_always_nll_pp"] for r in rs])),
                rdm=float(np.mean([r["regret_always_dm_pp"] for r in rs])),
                rop=float(np.mean([r["regret_always_opc_pp"] for r in rs])),
            )
        )

    lines += ["", "## Overall (all cells × seeds)", ""]
    if all_rows:
        lines.append(
            f"- soft SNIPS match oracle: {100*np.mean([r['snips_match'] for r in all_rows]):.1f}%"
        )
        lines.append(
            f"- **greedy SNIPS match oracle: {100*np.mean([r['snips_g_match'] for r in all_rows]):.1f}%**"
        )
        lines.append(
            f"- always-DM / OPC / NLL: "
            f"{100*np.mean([r['always_dm_match'] for r in all_rows]):.1f}% / "
            f"{100*np.mean([r['always_opc_match'] for r in all_rows]):.1f}% / "
            f"{100*np.mean([r['always_nll_match'] for r in all_rows]):.1f}%"
        )
        lines.append(
            f"- mean regret pp: soft={np.mean([r['regret_snips_pp'] for r in all_rows]):+.3f}, "
            f"greedy-SNIPS={np.mean([r['regret_snips_g_pp'] for r in all_rows]):+.3f}, "
            f"DM={np.mean([r['regret_always_dm_pp'] for r in all_rows]):+.3f}, "
            f"OPC={np.mean([r['regret_always_opc_pp'] for r in all_rows]):+.3f}, "
            f"NLL={np.mean([r['regret_always_nll_pp'] for r in all_rows]):+.3f}"
        )
        # clip ladder (present when multi-clip fields exist)
        clip_tags = [_clip_tag(c) for c in GREEDY_CLIPS]
        if all(f"snips_g{t}_match" in all_rows[0] for t in clip_tags):
            lines += ["", "## Greedy SNIPS clip ladder", ""]
            lines.append("| clip M | hit% | mean regret pp |")
            lines.append("|---|---:|---:|")
            for t in clip_tags:
                hit = 100 * np.mean([r[f"snips_g{t}_match"] for r in all_rows])
                reg = float(np.mean([r[f"regret_snips_g{t}_pp"] for r in all_rows]))
                lines.append(f"| {t} | {hit:.1f}% | {reg:+.3f} |")
            lines.append(
                f"| soft (softmax, clip {int(CLIP_M)}) | "
                f"{100*np.mean([r['snips_match'] for r in all_rows]):.1f}% | "
                f"{np.mean([r['regret_snips_pp'] for r in all_rows]):+.3f} |"
            )

        conf_specs = [("soft SNIPS (softmax π, clip 10)", "snips_pick")]
        if all(f"snips_g{t}_pick" in all_rows[0] for t in clip_tags):
            for t in clip_tags:
                conf_specs.append((f"greedy SNIPS clip:{t}", f"snips_g{t}_pick"))
        else:
            conf_specs.append(("greedy SNIPS clip:10", "snips_g_pick"))
        for title, key in conf_specs:
            lines += ["", f"## Confusion: {title}", ""]
            conf = defaultdict(int)
            for r in all_rows:
                conf[(r["oracle"], r[key])] += 1
            lines.append("| oracle \\ pick | nll | opc | dm | total |")
            lines.append("|---|---:|---:|---:|---:|")
            for o in METHODS:
                vals = [conf[(o, p)] for p in METHODS]
                lines.append(
                    f"| {o} | {vals[0]} | {vals[1]} | {vals[2]} | {sum(vals)} |"
                )
            col = [sum(conf[(o, p)] for o in METHODS) for p in METHODS]
            lines.append(f"| **total** | {col[0]} | {col[1]} | {col[2]} | {sum(col)} |")
    lines += ["", f"Wrote `{OUT / 'snips_ship_rule_long.csv'}`.", ""]
    return "\n".join(lines)


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="override seeds for all selected cells (default: each cell's locked seeds)")
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-tag", default="", help="optional suffix for shard CSVs (parallel GPUs)")
    args = ap.parse_args()
    want = set(args.cells) if args.cells else None
    cells = [c for c in CELLS if want is None or c[0] in want]
    jobs = []
    for c in cells:
        seeds = args.seeds if args.seeds is not None else c[6]
        # c = (cell_id, family, gamma, n, run_tag, bias, seeds)
        base = c[:6]  # drop seed list
        for s in seeds:
            jobs.append((*base, s, args.device))

    rows = []
    # job = (cell_id, family, gamma, n, run_tag, bias, seed, device)
    if args.max_workers <= 1:
        for j in jobs:
            print(f"... {j[0]} seed={j[6]}", flush=True)
            rows.append(one_cell(*j))
            print(
                f"done {j[0]} seed={j[6]} snips={rows[-1]['snips_pick']} "
                f"oracle={rows[-1]['oracle']} match={rows[-1]['snips_match']}",
                flush=True,
            )
    else:
        # multi-process: each worker one GPU via CUDA_VISIBLE_DEVICES set by launcher
        with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(one_cell, *j): j for j in jobs}
            for fut in as_completed(futs):
                j = futs[fut]
                rows.append(fut.result())
                print(f"done {j[0]} seed={j[6]}", flush=True)

    rows.sort(key=lambda r: (r["cell_id"], r["seed"]))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.out_tag}" if args.out_tag else ""
    path = OUT / f"snips_ship_rule_long{tag}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows)
    (OUT / f"snips_ship_rule_SUMMARY{tag}.md").write_text(md)
    print(md)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
