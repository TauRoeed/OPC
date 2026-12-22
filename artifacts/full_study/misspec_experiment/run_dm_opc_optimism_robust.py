#!/usr/bin/env python3
"""Retrain OPC+DM; SNIPS duel with DM-optimism corrections + paired bootstrap LCB.

Implements PROTOCOL_DRAFT_dm_opc_optimism.md on the locked F/N grid.
Only trains {opc, dm} (NLL skipped). Writes shard CSV for parallel GPUs.

Post-process with analyze_dm_opc_optimism_robust.py (LOO-cell + seed bootstrap).
"""
from __future__ import annotations

import csv
import importlib.util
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
from utils.seeding import derive_seed, seed_everything
from utils.simulation_utils import collate_prebatched

_SHIP = Path(__file__).resolve().parent / "run_snips_ship_rule.py"
_spec = importlib.util.spec_from_file_location("snips_ship_rule", _SHIP)
_ship = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_ship)
CELLS = _ship.CELLS
SPECS = _ship.SPECS
OUT = _ship.OUT
CLIP_M = _ship.CLIP_M
VAL_SIZE = _ship.VAL_SIZE
REG_SIZE = _ship.REG_SIZE
build_dataset = _ship.build_dataset
find_run_dir = _ship.find_run_dir
load_best_params = _ship.load_best_params
greedy_pi_at_logged = _ship.greedy_pi_at_logged

ARMS = ("opc", "dm")
BOOT_B = 400
TAU = 0.02
LAMS = (0.0, 0.1, 0.25, 0.5, 1.0)
LCB_CS = (0.0, 0.5, 1.0, 1.645, 1.96)


def train_arm(dataset, train_data, scores_t, params, seed, method, device, train_size):
    seed_everything(derive_seed(seed, "opc", int(train_size), "trial", int(params["trial_number"])))
    our_x = np.asarray(dataset["our_x"], dtype=np.float32)
    our_a = np.asarray(dataset["our_a"], dtype=np.float32)
    n_users, emb_dim = our_x.shape
    n_actions = int(dataset["n_actions"])
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)
    loss_name = str(params["policy_loss"]).lower()
    learn_click = False  # opc/dm only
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
        click_bias=0.0,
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
        model, loader, scores_t, criterion=criterion,
        num_epochs=int(params["num_epochs"]), lr=float(params["lr"]),
        lr_decay=float(params["lr_decay"]), device=str(device), weight_decay=0.0,
    )
    model.eval()
    trial_x, trial_a = model.get_params()
    return (
        trial_x.detach().cpu().numpy().astype(np.float32),
        trial_a.detach().cpu().numpy().astype(np.float32),
    )


def _snips(w: np.ndarray, reward: np.ndarray) -> float:
    sw = float(w.sum())
    return float((w * reward).sum() / sw) if sw > 0 else float("nan")


def _ess_frac(w: np.ndarray) -> float:
    sw = float(w.sum())
    w2 = float(np.dot(w, w))
    if w2 <= 0:
        return 0.0
    return float((sw * sw) / w2) / max(len(w), 1)


def arm_weights(ux, ua, val_data, dataset):
    users = np.asarray(val_data["x_idx"], dtype=np.int64)
    actions = np.asarray(val_data["a"], dtype=np.int64)
    rewards = np.asarray(val_data["r"], dtype=np.float64)
    pscore = np.asarray(val_data["pscore"], dtype=np.float64)
    pi = _batched_pi_at_logged_actions(
        ux, ua, users, actions, policy_temperature=_policy_temperature(dataset),
    )
    pi_g = greedy_pi_at_logged(ux, ua, users, actions)
    w_soft = np.minimum(pi / np.maximum(pscore, 1e-12), float(CLIP_M))
    w_ginf = pi_g / np.maximum(pscore, 1e-12)
    true_g = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
    return dict(
        w_soft=w_soft, w_ginf=w_ginf, rewards=rewards,
        soft=_snips(w_soft, rewards),
        ginf=_snips(w_ginf, rewards),
        soft_ess=_ess_frac(w_soft),
        gess=_ess_frac(w_ginf),
        gmatch=float(pi_g.mean()),
        true=true_g,
        opt=max(0.0, _snips(w_soft, rewards) - _snips(w_ginf, rewards)),
    )


def hybrid_score(arm: dict, lam_dm: float = 0.0, is_dm: bool = False) -> float:
    if arm["gess"] >= TAU:
        return arm["ginf"]
    soft = arm["soft"]
    if is_dm and lam_dm > 0:
        return soft - lam_dm * arm["opt"]
    return soft


def paired_boot_delta(
    w_dm: np.ndarray, w_opc: np.ndarray, reward: np.ndarray, B: int, rng: np.random.Generator,
) -> dict:
    """Paired bootstrap of SNIPS_dm − SNIPS_opc on shared indices."""
    n = len(reward)
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, n)
        r = reward[idx]
        deltas[b] = _snips(w_dm[idx], r) - _snips(w_opc[idx], r)
    mu = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1))
    return dict(
        mean=mu, se=se,
        p10=float(np.percentile(deltas, 10)),
        p50=float(np.percentile(deltas, 50)),
        p90=float(np.percentile(deltas, 90)),
        frac_pos=float(np.mean(deltas > 0)),
    )


def hybrid_weights(arm: dict, lam_dm: float, is_dm: bool) -> np.ndarray:
    """Point-estimate hybrid uses ginf or soft weights; bootstrap that same choice."""
    if arm["gess"] >= TAU:
        return arm["w_ginf"]
    # Soft path; DM optimism is a scalar penalty on the SNIPS value, not on weights.
    # For bootstrap LCB we bootstrap soft SNIPS then subtract λ·opt (opt from full sample).
    return arm["w_soft"]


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

    run_dir = find_run_dir(run_tag, seed)
    arms = {}
    out = dict(
        cell_id=cell_id, family=family_key, bias=str(bias),
        gamma=float(gamma), train_size=int(n), seed=int(seed),
        panel="N" if str(cell_id).startswith("N") else "F",
    )
    for method in ARMS:
        params = load_best_params(run_dir, method, n)
        ux, ua = train_arm(
            dataset, train_data, scores_t, params, seed, method, device_t, int(n),
        )
        arms[method] = arm_weights(ux, ua, val_data, dataset)
        a = arms[method]
        out[f"{method}_true"] = a["true"]
        out[f"{method}_soft"] = a["soft"]
        out[f"{method}_ginf"] = a["ginf"]
        out[f"{method}_gess"] = a["gess"]
        out[f"{method}_sess"] = a["soft_ess"]
        out[f"{method}_gmatch"] = a["gmatch"]
        out[f"{method}_opt"] = a["opt"]
        out[f"{method}_study_true"] = params["study_greedy"]

    # oracle among {opc,dm}; also need nll true? skip — regret vs 2-arm + optional study
    out["oracle2"] = "opc" if arms["opc"]["true"] >= arms["dm"]["true"] else "dm"
    vstar2 = max(arms["opc"]["true"], arms["dm"]["true"])

    def regret(pick: str) -> float:
        return 100.0 * (vstar2 - arms[pick]["true"])

    # Point selectors
    soft_pick = "opc" if arms["opc"]["soft"] >= arms["dm"]["soft"] else "dm"
    hyb_pick = (
        "opc" if hybrid_score(arms["opc"]) >= hybrid_score(arms["dm"]) else "dm"
    )
    out["pick_soft"] = soft_pick
    out["pick_hyb002"] = hyb_pick
    out["reg2_soft"] = regret(soft_pick)
    out["reg2_hyb002"] = regret(hyb_pick)
    out["hit2_soft"] = int(soft_pick == out["oracle2"])
    out["hit2_hyb002"] = int(hyb_pick == out["oracle2"])

    for lam in LAMS:
        p = (
            "opc"
            if hybrid_score(arms["opc"], 0.0, False) >= hybrid_score(arms["dm"], lam, True)
            else "dm"
        )
        tag = str(lam).replace(".", "")
        out[f"pick_hyb_opt{tag}"] = p
        out[f"reg2_hyb_opt{tag}"] = regret(p)
        out[f"hit2_hyb_opt{tag}"] = int(p == out["oracle2"])

    # Paired bootstrap on hybrid weights (ginf if ESS ok else soft)
    rng = np.random.default_rng(derive_seed(seed, "boot_snips_delta", int(n)))
    w_opc = hybrid_weights(arms["opc"], 0.0, False)
    w_dm = hybrid_weights(arms["dm"], 0.0, False)
    # When hybrid uses different estimators, still paired on same indices via SNIPS of those weights
    boot = paired_boot_delta(w_dm, w_opc, arms["opc"]["rewards"], BOOT_B, rng)
    out["boot_delta_mean"] = boot["mean"]
    out["boot_delta_se"] = boot["se"]
    out["boot_delta_p10"] = boot["p10"]
    out["boot_delta_p50"] = boot["p50"]
    out["boot_delta_frac_pos"] = boot["frac_pos"]
    # Point hybrid delta (with optional DM opt subtracted from mean)
    point_delta = hybrid_score(arms["dm"]) - hybrid_score(arms["opc"])
    out["point_hyb_delta"] = point_delta

    for c in LCB_CS:
        # LCB on bootstrap mean: ship DM if mean - c*se > 0
        pick = "dm" if (boot["mean"] - c * boot["se"]) > 0 else "opc"
        tag = str(c).replace(".", "")
        out[f"pick_boot_lcb{tag}"] = pick
        out[f"reg2_boot_lcb{tag}"] = regret(pick)
        out[f"hit2_boot_lcb{tag}"] = int(pick == out["oracle2"])

    # percentile rule
    pick_p10 = "dm" if boot["p10"] > 0 else "opc"
    out["pick_boot_p10"] = pick_p10
    out["reg2_boot_p10"] = regret(pick_p10)
    out["hit2_boot_p10"] = int(pick_p10 == out["oracle2"])

    # Soft-path DM-opt + bootstrap LCB on soft weights only (for low-ESS regime analysis)
    rng2 = np.random.default_rng(derive_seed(seed, "boot_soft_delta", int(n)))
    boot_soft = paired_boot_delta(
        arms["dm"]["w_soft"], arms["opc"]["w_soft"], arms["opc"]["rewards"], BOOT_B, rng2,
    )
    out["boot_soft_delta_mean"] = boot_soft["mean"]
    out["boot_soft_delta_se"] = boot_soft["se"]
    out["boot_soft_delta_p10"] = boot_soft["p10"]
    for c in LCB_CS:
        # Pessimize DM by subtracting λ·opt from mean before LCB; λ fixed 1.0 variant
        for lam in (0.0, 1.0):
            adj = boot_soft["mean"] - lam * arms["dm"]["opt"]
            pick = "dm" if (adj - c * boot_soft["se"]) > 0 else "opc"
            tag = f"soft_lcb{str(c).replace('.', '')}_opt{str(lam).replace('.', '')}"
            out[f"pick_{tag}"] = pick
            out[f"reg2_{tag}"] = regret(pick)
            out[f"hit2_{tag}"] = int(pick == out["oracle2"])

    return out


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()

    want = set(args.cells) if args.cells else None
    cells = [c for c in CELLS if want is None or c[0] in want]
    jobs = []
    for c in cells:
        seeds = args.seeds if args.seeds is not None else c[6]
        base = c[:6]
        for s in seeds:
            jobs.append((*base, s, args.device))

    rows = []
    if args.max_workers <= 1:
        for j in jobs:
            print(f"... {j[0]} seed={j[6]}", flush=True)
            rows.append(one_cell(*j))
            r = rows[-1]
            print(
                f"done {j[0]} seed={j[6]} hyb={r['pick_hyb002']} "
                f"boot_lcb1={r['pick_boot_lcb10']} oracle2={r['oracle2']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(one_cell, *j): j for j in jobs}
            for fut in as_completed(futs):
                j = futs[fut]
                rows.append(fut.result())
                print(f"done {j[0]} seed={j[6]}", flush=True)

    rows.sort(key=lambda r: (r["cell_id"], r["seed"]))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.out_tag}" if args.out_tag else ""
    path = OUT / f"dm_opc_optimism_long{tag}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path} n={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
