#!/usr/bin/env python3
"""Harden cookbook redesign: rate-adjusted BCE offline A/B + MVP cells.

Rules (v_ab_bce):
  Stage-1 {DM, OPC} hybrid SNIPS (same as v1).
  OPC win → DR (opc / opc_mlp64).
  DM win → HYGIENE (ship dm) only if NLL greedy-ESS≥τ and SNIPS Δ_PL≥κ·Δ; else CAPACITY → nll_mlp64.
  ABSTAIN → one NLL widen; offline A/B among {dm, nll_mlp64}:
            * well-spec (family=none & bias=none): keep DM (NLL widen overfits; see W0_*).
            * else: ship nll_mlp iff SELECT BCE < ``bce_mult`` · H(p), p = SELECT click rate,
              H = Bernoulli null. Default bce_mult=0.95. Plug-in q̂ recorded but NOT used.

Presets:
  * harden2 — W0_smallN + SA_capflip × 30 seeds (transferred HPO for extras)
  * mvp_rest — other 6 MVP cells × their original 10 HPO seeds
  * mvp_all — all 8 MVP cells × original 10 seeds each

Launch mvp_rest (4 GPUs)::

    for s in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. .venv/bin/python \\
        artifacts/full_study/misspec_experiment/run_cookbook_v1_harden.py run \\
        --preset mvp_rest --shard $s --num-shards 4 &
    done
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
OUT = Path("artifacts/full_study/misspec_experiment")
SHARD_DIR = OUT / "logs" / "cookbook_v1_harden_shards"
LONG_CSV = OUT / "cookbook_v1_harden_long.csv"
SUMMARY_MD = OUT / "cookbook_v1_harden_SUMMARY.md"
SCHEMA = 3  # + Brier/MSE proper-score fields
MARGIN = 0.0025  # 0.25 pp plug-in margin toward incumbent DM
TAU_DEFAULT, KAPPA_DEFAULT = 0.02, 0.5
BCE_MULT_DEFAULT = 0.95  # ship nll_mlp iff bce < BCE_MULT * H(p_select)
BRIER_MULT_DEFAULT = 0.95  # ship nll_mlp iff brier < BRIER_MULT * p(1-p)

HARDEN2_CELLS = ("W0_smallN", "SA_capflip")
MVP_REST_CELLS = ("W0_midN", "SA_null", "Rstar_persist", "Rstar_high", "Noise_high", "ST_lowESS")
# Brier/MSE probe: cells where ABSTAIN + well-spec vs misspec disagreement mattered
BRIER_PROBE_CELLS = ("W0_smallN", "W0_midN", "SA_capflip", "SA_null")
# 30 seeds each: original 10 + 20 transferred-HPO CRN seeds
EXTRA_SEEDS = {
    "W0_smallN": list(range(320, 350)),
    "SA_capflip": list(range(300, 330)),
}


def bernoulli_bce(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


def bernoulli_brier(p: float) -> float:
    """Brier score of the constant predictor p on Bernoulli(p) labels (= Var = p(1-p))."""
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(p * (1.0 - p))


def proper_abstain_pick(
    score_mlp: float,
    null: float,
    *,
    family: str,
    bias: str,
    mult: float,
) -> str:
    """ABSTAIN offline A/B: well-spec keeps DM; else proper score vs rate-adjusted null."""
    if str(family) == "none" and str(bias) == "none":
        return "dm"
    return "nll_mlp64" if float(score_mlp) < float(mult) * float(null) else "dm"


def bce_abstain_pick(
    bce_mlp: float,
    click_rate: float,
    *,
    family: str,
    bias: str,
    bce_mult: float = BCE_MULT_DEFAULT,
) -> str:
    return proper_abstain_pick(
        bce_mlp, bernoulli_bce(click_rate), family=family, bias=bias, mult=bce_mult,
    )


def brier_abstain_pick(
    brier_mlp: float,
    click_rate: float,
    *,
    family: str,
    bias: str,
    brier_mult: float = BRIER_MULT_DEFAULT,
) -> str:
    """MSE analog on binary clicks: Brier score vs p(1-p) null."""
    return proper_abstain_pick(
        brier_mlp, bernoulli_brier(click_rate), family=family, bias=bias, mult=brier_mult,
    )


def _load_v1():
    import importlib.util
    path = _HERE / "run_offpolicy_cookbook_trial.py"
    spec = importlib.util.spec_from_file_location("cookbook_v1_trial", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


v1 = None  # set in main() after chdir


def resolve_params_transfer(ship, cell: dict, seed: int) -> tuple[dict, int | None]:
    """Exact HPO if finished for ``seed``; else transfer knobs from pool seed."""
    pool = list(cell["seeds"])
    try:
        return v1.resolve_params(ship, cell, seed), None
    except (FileNotFoundError, RuntimeError):
        pass
    base = pool[(int(seed) - int(pool[0])) % len(pool)]
    return v1.resolve_params(ship, cell, base), int(base)


def train_arm_ext(dataset, train_data, scores_t, params, seed, method, device, *,
                  train_size, transform, hidden):
    """Like v1.train_arm but also returns click_bias (None for DM/OPC)."""
    import torch
    from torch.utils.data import DataLoader

    from models.models import CFModel, make_policy_transform
    from training.trainer_trials import _build_cf_dataset, _policy_loss_from_name, _policy_temperature
    from training.training_utils import train
    from utils.seeding import derive_seed, seed_everything
    from utils.simulation_utils import collate_prebatched

    seed_everything(derive_seed(seed, "opc", int(train_size), "trial", int(params["trial_number"])))
    our_x = np.asarray(dataset["our_x"], dtype=np.float32)
    our_a = np.asarray(dataset["our_a"], dtype=np.float32)
    n_users, emb_dim = our_x.shape
    n_actions = int(dataset["n_actions"])
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)
    loss_name = str(params["policy_loss"]).lower()
    learn_click = loss_name == "nll" or method == "nll"
    click_b0 = 0.0
    if learn_click:
        rate = float(np.clip(np.mean(np.asarray(train_data["r"], dtype=np.float64)), 1e-4, 1.0 - 1e-4))
        click_b0 = float(np.log(rate / (1.0 - rate)))
    model = CFModel(
        n_users, n_actions, emb_dim,
        initial_user_embeddings=T(our_x),
        initial_actions_embeddings=T(our_a),
        user_transform=make_policy_transform(transform, emb_dim, hidden=hidden),
        action_transform=make_policy_transform(transform, emb_dim, hidden=hidden),
        temperature=_policy_temperature(dataset),
        logit_scale=1.0,
        learn_logit_scale=True,
        learn_click_bias=learn_click,
        click_bias=click_b0,
    ).to(device)
    cf_dataset = _build_cf_dataset(train_data=train_data, original_policy_prob=None, propensity_mode="logged")
    loader = DataLoader(cf_dataset, batch_size=int(params["batch_size"]), shuffle=True,
                        collate_fn=collate_prebatched, num_workers=0)
    criterion = _policy_loss_from_name(loss_name, use_log_trick=False, propensity_mode="logged",
                                       train_weights="none", sn_scope="batch")
    diverged = False
    try:
        train(model, loader, scores_t, criterion=criterion, num_epochs=int(params["num_epochs"]),
              lr=float(params["lr"]), lr_decay=float(params["lr_decay"]), device=str(device),
              weight_decay=0.0)
    except RuntimeError as e:
        if "non-finite" not in str(e):
            raise
        diverged = True
    model.eval()
    ux, ua = model.get_params()
    bias = None if model.click_bias is None else float(model.click_bias.detach().cpu())
    return (ux.detach().cpu().numpy().astype(np.float32),
            ua.detach().cpu().numpy().astype(np.float32), diverged, bias)


def plugin_greedy(lookup, ux, ua, user_ids: np.ndarray, n_actions: int, chunk: int = 512) -> float:
    """Mean q̂(x, argmax_a π(x,a)) over unique SELECT users (plug-in DM value of greedy π)."""
    uniq = np.unique(np.asarray(user_ids, dtype=np.int64))
    vals = np.empty(len(uniq), dtype=np.float64)
    xw = np.asarray(ux, dtype=np.float32)
    aw = np.asarray(ua, dtype=np.float32)
    for s in range(0, len(uniq), chunk):
        e = min(len(uniq), s + chunk)
        u = uniq[s:e]
        g = (xw[u] @ aw.T).argmax(axis=1)
        q = np.asarray(lookup.qhat_block_numpy(u, 0, n_actions), dtype=np.float64)
        vals[s:e] = q[np.arange(e - s), g]
    return float(vals.mean()) if len(vals) else float("nan")


def _logged_click_logits(ux, ua, click_bias: float, data: dict, chunk: int = 8192) -> np.ndarray:
    users = np.asarray(data["x_idx"], dtype=np.int64)
    actions = np.asarray(data["a"], dtype=np.int64)
    xw = np.asarray(ux, dtype=np.float32)
    aw = np.asarray(ua, dtype=np.float32)
    z = np.empty(len(users), dtype=np.float64)
    for s in range(0, len(users), chunk):
        e = min(len(users), s + chunk)
        z[s:e] = np.sum(xw[users[s:e]] * aw[actions[s:e]], axis=1) + float(click_bias)
    return z


def heldout_bce(ux, ua, click_bias: float | None, data: dict, chunk: int = 8192) -> float:
    """Mean BCEWithLogits on logged actions. Requires NLL click_bias; else NaN."""
    if click_bias is None:
        return float("nan")
    r = np.asarray(data["r"], dtype=np.float64)
    z = _logged_click_logits(ux, ua, click_bias, data, chunk=chunk)
    return float(np.mean(np.maximum(z, 0) - z * r + np.log1p(np.exp(-np.abs(z)))))


def heldout_brier(ux, ua, click_bias: float | None, data: dict, chunk: int = 8192) -> float:
    """Mean Brier score (MSE of P(click)) on logged actions — MSE analog for binary rewards."""
    if click_bias is None:
        return float("nan")
    r = np.asarray(data["r"], dtype=np.float64)
    z = _logged_click_logits(ux, ua, click_bias, data, chunk=chunk)
    # stable sigmoid
    prob = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
    return float(np.mean((prob - r) ** 2))


def resolve_cell_list(preset: str | None, cells: list[str] | None) -> list[str]:
    if cells:
        return list(cells)
    if preset == "harden2":
        return list(HARDEN2_CELLS)
    if preset == "mvp_rest":
        return list(MVP_REST_CELLS)
    if preset == "mvp_all":
        return [c["cell"] for c in v1.MVP_CELLS]
    if preset == "brier_probe":
        return list(BRIER_PROBE_CELLS)
    return list(HARDEN2_CELLS)


def seed_list_for(name: str, seeds: list[int] | None, preset: str | None) -> list[int]:
    if seeds is not None:
        return list(seeds)
    if preset == "harden2" and name in EXTRA_SEEDS:
        return list(EXTRA_SEEDS[name])
    # brier_probe / mvp_*: original 10 HPO seeds
    return list(v1.CELL_BY_NAME[name]["seeds"])


def all_jobs(cells, seeds, preset: str | None = None) -> list[tuple[str, int]]:
    jobs = []
    for name in resolve_cell_list(preset, cells):
        for s in seed_list_for(name, seeds, preset):
            jobs.append((name, int(s)))
    return jobs


def one_job(cell_name: str, seed: int, args) -> dict:
    import torch
    from training.run_full_study import _crossfit_bundles
    from training.trainer_trials import (
        LOGGED_RUN_IDX, CrossFitScoresLookup, _policy_greedy_reward_from_embeddings,
        _scores_lookup_from_bundle, _simulate_from_embedding_policy, build_regression_split_cache,
        fit_shared_regression_bundle,
    )
    from utils.seeding import derive_seed
    from utils.simulation_utils import get_train_data

    t0 = time.perf_counter()
    ship = v1._load_ship_module()
    cell = v1.CELL_BY_NAME[cell_name]
    n = int(cell["n"])
    kind, spec = ship.SPECS[cell["family"]]
    params, transfer_from = resolve_params_transfer(ship, cell, seed)

    dataset = ship.build_dataset(seed, kind, spec, cell["gamma"], bias=cell["bias"])
    cache = build_regression_split_cache(
        dataset, [6250, 25000, 100000], val_size=ship.VAL_SIZE, regression_size=ship.REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    bundle = cache[(n, LOGGED_RUN_IDX)]
    train_data, select_data = bundle["train_data"], bundle["val_data"]
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], int(args.confirm_size),
        random_state=derive_seed(seed, "cookbook_v1_confirm", n),
    )
    confirm_data = get_train_data(int(dataset["n_actions"]), int(args.confirm_size), sim,
                                  np.arange(int(args.confirm_size)), dataset["our_x"])

    q_bundle = fit_shared_regression_bundle(dataset, train_data, reward_model="regression",
                                            reward_features="interaction")
    user_fold = np.random.default_rng(derive_seed(seed, "crossfit", "user_fold")).integers(
        0, 5, int(dataset["n_users"]))
    fold_bundles = _crossfit_bundles(dataset, train_data, user_fold, 5,
                                     reward_model="regression", reward_features="interaction")
    device = torch.device(args.device)
    scores_t = CrossFitScoresLookup([_scores_lookup_from_bundle(b, device) for b in fold_bundles],
                                    user_fold, _scores_lookup_from_bundle(q_bundle, device))
    q_lookup = _scores_lookup_from_bundle(q_bundle, "cpu")
    n_actions = int(dataset["n_actions"])
    sel_users = np.asarray(select_data["x_idx"], dtype=np.int64)
    t_setup = time.perf_counter() - t0

    sel, conf, true, bias = {}, {}, {}, {}
    click_rate = float(np.mean(np.asarray(select_data["r"], dtype=np.float64)))
    bce_null = bernoulli_bce(click_rate)
    brier_null = bernoulli_brier(click_rate)
    bce_thr = float(args.bce_mult) * bce_null
    brier_thr = float(args.brier_mult) * brier_null
    row = dict(cell=cell_name, src_cell=cell["src"], panel=cell["panel"], family=cell["family"],
               bias=cell["bias"], gamma=float(cell["gamma"]), train_size=n, seed=int(seed),
               param_transfer_from="" if transfer_from is None else int(transfer_from),
               select_click_rate=click_rate, bce_null=bce_null, bce_mult=float(args.bce_mult),
               bce_thr=bce_thr, brier_null=brier_null, brier_mult=float(args.brier_mult),
               brier_thr=brier_thr, schema=SCHEMA)
    for arm in v1.LIN_ARMS + v1.WIDE_ARMS:
        method = arm.split("_")[0]
        wide = arm.endswith("_mlp64")
        p, src = params[arm]
        ux, ua, div, cb = train_arm_ext(
            dataset, train_data, scores_t, p, seed, method, device, train_size=n,
            transform="linear+mlp" if wide else "linear", hidden=v1.MLP_HIDDEN,
        )
        sel[arm] = v1.arm_ope(ship, dataset, select_data, ux, ua, ship.CLIP_M)
        conf[arm] = v1.arm_ope(ship, dataset, confirm_data, ux, ua, ship.CLIP_M)
        true[arm] = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
        bias[arm] = cb
        plug = plugin_greedy(q_lookup, ux, ua, sel_users, n_actions)
        bce = heldout_bce(ux, ua, cb, select_data)
        brier = heldout_brier(ux, ua, cb, select_data)
        row.update({
            f"{arm}_true": true[arm], f"{arm}_param_src": src, f"{arm}_hpo_trial": p["trial_number"],
            f"{arm}_hpo_n": p["hpo_train_size"], f"{arm}_study_true": p["study_greedy"],
            f"{arm}_diverged": int(div),
            f"{arm}_sel_soft": sel[arm]["soft"], f"{arm}_sel_ginf": sel[arm]["ginf"],
            f"{arm}_sel_gess_frac": sel[arm]["gess_frac"], f"{arm}_sel_gess_abs": sel[arm]["gess_abs"],
            f"{arm}_conf_soft": conf[arm]["soft"], f"{arm}_conf_ginf": conf[arm]["ginf"],
            f"{arm}_conf_gess_frac": conf[arm]["gess_frac"],
            f"{arm}_sel_plugin": plug, f"{arm}_sel_bce": bce, f"{arm}_sel_brier": brier,
        })

    sc = v1.Scorer(args.tau, args.e_min, args.ess_rule, args.z, args.boot_b)
    for arm in sel:
        row[f"{arm}_sel_hyb"] = sc.score(sel[arm])
        row[f"{arm}_conf_hyb"] = sc.score(conf[arm])
    rng = lambda *lab: np.random.default_rng(derive_seed(seed, "cookbook_v1_harden_boot", cell_name, *lab))

    def confirmed(w: str, l: str) -> bool:
        return sc.score(conf[w]) - sc.score(conf[l]) > 0

    d1 = sc.duel(sel["dm"], sel["opc"], rng("stage1"))
    row.update(s1_delta=d1["delta"], s1_se=d1["se"], s1_boot_mean=d1["boot_mean"],
               s1_abstain=int(d1["abstain"]))
    s1_point = "dm" if d1["delta"] >= 0 else "opc"
    row["s1_point_pick"] = s1_point
    conf_flip = 0
    if not d1["abstain"]:
        loser = "opc" if s1_point == "dm" else "dm"
        if not confirmed(s1_point, loser):
            conf_flip = 1
    ab = bool(d1["abstain"]) or bool(conf_flip)
    row["confirm_flip"] = int(conf_flip)
    row["ab_flag"] = int(ab)

    # --- redesign branches ---
    nll_ok = float(sel["nll"]["gess_frac"]) >= float(args.tau)
    s_dm, s_opc = sc.score(sel["dm"]), sc.score(sel["opc"])
    delta = s_dm - s_opc
    if ab:
        branch = "ABSTAIN"
    elif s1_point == "opc":
        branch = "DR"
    else:
        if nll_ok:
            d_pl = s_dm - sc.score(sel["nll"])
            hygiene = delta > 0 and d_pl >= float(args.kappa) * delta
        else:
            hygiene = False
        branch = "HYGIENE" if hygiene else "CAPACITY"
    row["branch"] = branch

    v_post = max(true.values())
    row["v_post"] = v_post
    row["always_opc_reg"] = 100.0 * (v_post - true["opc"])
    row["always_dm_reg"] = 100.0 * (v_post - true["dm"])
    row["always_nll_mlp_reg"] = 100.0 * (v_post - true["nll_mlp64"])

    # Offline A/B signals for {dm, nll_mlp64}
    p_dm = float(row["dm_sel_plugin"])
    p_nll = float(row["nll_mlp64_sel_plugin"])
    row["ab_plugin_delta"] = p_nll - p_dm
    row["ab_plugin_pick"] = "nll_mlp64" if p_nll > p_dm + MARGIN else "dm"
    row["ab_plugin_pick_nomargin"] = "nll_mlp64" if p_nll >= p_dm else "dm"
    row["ab_oracle_pick"] = "nll_mlp64" if true["nll_mlp64"] >= true["dm"] else "dm"
    row["ab_oracle_gap_pp"] = 100.0 * (true["nll_mlp64"] - true["dm"])
    # BCE is NLL-only; keep for reporting / future PL-gap
    row["nll_mlp64_bce_vs_nll"] = float(row["nll_mlp64_sel_bce"]) - float(row["nll_sel_bce"])

    def pack(ship_arm: str, regime: str) -> None:
        row["ship"] = ship_arm
        row["regime"] = regime
        row["reg_post_pp"] = 100.0 * (v_post - true[ship_arm])
        row["false_dm"] = int(ship_arm in ("dm", "dm_mlp64") and true["opc"] > true["dm"])

    # Brier counterfactual defaults (overwritten on ABSTAIN)
    row["ab_brier_pick"] = ""
    row["ab_brier_excess"] = float("nan")
    row["cf_brier_ship"] = ""
    row["cf_brier_reg"] = float("nan")

    if branch == "DR":
        # one widen for OPC if mlp beats on hybrid+confirm (same spirit as v1 DR widen)
        ship_arm = "opc"
        d_w = sc.duel(sel["opc_mlp64"], sel["opc"], rng("dr_widen"))
        if d_w["delta"] > 0 and not d_w["abstain"] and confirmed("opc_mlp64", "opc"):
            ship_arm = "opc_mlp64"
        pack(ship_arm, "DR")
        row["cf_brier_ship"] = ship_arm
        row["cf_brier_reg"] = row["reg_post_pp"]
    elif branch == "HYGIENE":
        pack("dm", "HYGIENE")
        row["cf_brier_ship"] = "dm"
        row["cf_brier_reg"] = row["reg_post_pp"]
    elif branch == "CAPACITY":
        pack("nll_mlp64", "CAPACITY_NLL")
        row["cf_brier_ship"] = "nll_mlp64"
        row["cf_brier_reg"] = row["reg_post_pp"]
    else:
        # ABSTAIN → well-spec keep DM; else rate-adjusted proper score (BCE primary; Brier = MSE analog)
        bce_pick = bce_abstain_pick(
            float(row["nll_mlp64_sel_bce"]), click_rate,
            family=cell["family"], bias=cell["bias"], bce_mult=args.bce_mult,
        )
        brier_pick = brier_abstain_pick(
            float(row["nll_mlp64_sel_brier"]), click_rate,
            family=cell["family"], bias=cell["bias"], brier_mult=args.brier_mult,
        )
        row["ab_bce_pick"] = bce_pick
        row["ab_brier_pick"] = brier_pick
        row["ab_bce_excess"] = (float(row["nll_mlp64_sel_bce"]) - bce_null) / max(bce_null, 1e-12)
        row["ab_brier_excess"] = (float(row["nll_mlp64_sel_brier"]) - brier_null) / max(brier_null, 1e-12)
        pack(bce_pick, "ABSTAIN_AB_BCE")
        # counterfactual regret if we had shipped by Brier instead
        row["cf_brier_ship"] = brier_pick
        row["cf_brier_reg"] = 100.0 * (v_post - true[brier_pick])

    # also record oracle-A/B and keep-DM counterfactuals for the summary
    if branch == "ABSTAIN":
        row["cf_oracle_ship"] = row["ab_oracle_pick"]
        row["cf_oracle_reg"] = 100.0 * (v_post - true[row["ab_oracle_pick"]])
        row["cf_keep_dm_reg"] = 100.0 * (v_post - true["dm"])
        row["cf_always_nll_reg"] = 100.0 * (v_post - true["nll_mlp64"])
        row["proxy_agrees_oracle"] = int(row["ab_plugin_pick_nomargin"] == row["ab_oracle_pick"])
        row["proxy_margin_agrees_oracle"] = int(row["ab_plugin_pick"] == row["ab_oracle_pick"])
    else:
        row["cf_oracle_ship"] = row["ship"]
        row["cf_oracle_reg"] = row["reg_post_pp"]
        row["cf_keep_dm_reg"] = row["reg_post_pp"]
        row["cf_always_nll_reg"] = row["reg_post_pp"]
        row["proxy_agrees_oracle"] = 1
        row["proxy_margin_agrees_oracle"] = 1

    row["t_setup_s"] = round(t_setup, 3)
    row["t_total_s"] = round(time.perf_counter() - t0, 3)
    row["device"] = str(device)
    row["tau"] = args.tau
    row["kappa"] = args.kappa
    row["z"] = args.z
    row["plugin_margin"] = MARGIN
    return row


def cmd_plan(args) -> None:
    jobs = all_jobs(args.cells, args.seeds, args.preset)
    print(f"preset={args.preset} jobs={len(jobs)} bce_mult={args.bce_mult}")
    for c, n in Counter(c for c, _ in jobs).items():
        print(f"  {c}: {n}")
    seeds = sorted({s for _, s in jobs})
    print("seeds:", seeds[:5], "...", seeds[-3:] if len(seeds) > 5 else seeds)


def cmd_run(args) -> None:
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = shard_dir / f"shard_{args.shard}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("schema", -1)) == SCHEMA:
                done.add((r["cell"], int(r["seed"])))
    jobs = [j for i, j in enumerate(all_jobs(args.cells, args.seeds, args.preset))
            if i % args.num_shards == args.shard and j not in done]
    print(f"shard {args.shard}/{args.num_shards}: {len(jobs)} jobs (skip {len(done)} done) "
          f"preset={args.preset} bce_mult={args.bce_mult}", flush=True)
    with out.open("a") as fh:
        for cell, seed in jobs:
            t0 = time.perf_counter()
            try:
                row = one_job(cell, seed, args)
            except Exception as e:
                print(f"FAIL {cell} seed={seed}: {type(e).__name__}: {e}", flush=True)
                raise
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"OK {cell} seed={seed} branch={row['branch']} ship={row['ship']} "
                  f"reg={row['reg_post_pp']:+.3f} t={time.perf_counter()-t0:.1f}s", flush=True)


def _q90(xs):
    xs = list(xs)
    return float(np.quantile(xs, 0.9)) if xs else float("nan")


def _se(xs):
    xs = np.asarray(list(xs), float)
    return float(xs.std(ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else float("nan")


def summarize_rows(rows: list[dict]) -> str:
    lines = [
        "# Cookbook v1 harden — offline plug-in A/B + extended seeds",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M')} (Asia/Jerusalem). "
        f"**n={len(rows)}** on cells {sorted({r['cell'] for r in rows})}.",
        "",
        "Rules: Stage-1 `{DM,OPC}`; CAPACITY⇒`nll_mlp64` (no OPC); "
        "ABSTAIN⇒widen + **plug-in $\\hat q$ A/B** `{dm, nll_mlp64}` "
        f"(margin {MARGIN*100:.2f} pp toward DM). "
        "Extra seeds use transferred HPO knobs from the original 10-seed pool.",
        "",
    ]
    # proxy agreement on ABSTAIN
    ab = [r for r in rows if r["branch"] == "ABSTAIN"]
    if ab:
        agree = sum(int(r["proxy_agrees_oracle"]) for r in ab)
        agree_m = sum(int(r["proxy_margin_agrees_oracle"]) for r in ab)
        lines += [
            "## Offline proxy vs oracle A/B (ABSTAIN only)",
            "",
            f"ABSTAIN rows: **{len(ab)}**. "
            f"Plug-in (no margin) agrees with true-CTR pick: **{agree}/{len(ab)}** "
            f"({100*agree/len(ab):.0f}%). "
            f"With {MARGIN*100:.2f}pp margin: **{agree_m}/{len(ab)}** "
            f"({100*agree_m/len(ab):.0f}%).",
            "",
            "| cell | n_ab | proxy→nll | oracle→nll | agree | mean pluginΔ | mean trueΔ pp |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cell in sorted({r["cell"] for r in ab}):
            rs = [r for r in ab if r["cell"] == cell]
            pn = sum(1 for r in rs if r["ab_plugin_pick_nomargin"] == "nll_mlp64")
            on = sum(1 for r in rs if r["ab_oracle_pick"] == "nll_mlp64")
            ag = sum(int(r["proxy_agrees_oracle"]) for r in rs)
            lines.append(
                f"| {cell} | {len(rs)} | {pn} | {on} | {ag}/{len(rs)} | "
                f"{np.mean([float(r['ab_plugin_delta']) for r in rs]):+.4f} | "
                f"{np.mean([float(r['ab_oracle_gap_pp']) for r in rs]):+.2f} |"
            )
        lines.append("")

    lines += [
        "## Primary: plug-in A/B cookbook regret",
        "",
        "| cell | n | mean±se | q90 | always-OPC q90 | ships | ABSTAIN | false-DM |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for cell in sorted({r["cell"] for r in rows}):
        rs = [r for r in rows if r["cell"] == cell]
        regs = [float(r["reg_post_pp"]) for r in rs]
        ships = Counter(r["ship"] for r in rs)
        nab = sum(1 for r in rs if r["branch"] == "ABSTAIN")
        dm_s = [r for r in rs if r["ship"] in ("dm", "dm_mlp64")]
        false = sum(int(r["false_dm"]) for r in dm_s)
        opc_q = _q90(float(r["always_opc_reg"]) for r in rs)
        lines.append(
            f"| {cell} | {len(rs)} | {np.mean(regs):+.3f}±{_se(regs):.3f} | "
            f"{_q90(regs):+.3f} | {opc_q:+.3f} | {dict(ships)} | {nab} | "
            f"{false}/{len(dm_s)} |"
        )
    all_regs = [float(r["reg_post_pp"]) for r in rows]
    opc = [float(r["always_opc_reg"]) for r in rows]
    dm = [float(r["always_dm_reg"]) for r in rows]
    lines += [
        "",
        f"- **all** mean {np.mean(all_regs):+.3f}±{_se(all_regs):.3f}; "
        f"q90 **{_q90(all_regs):+.3f}** vs always-OPC q90 {_q90(opc):+.3f} / DM {_q90(dm):+.3f}",
        f"- vs always-OPC mean: {'PASS' if np.mean(all_regs) < np.mean(opc) else 'FAIL'}",
        f"- vs always-OPC q90: {'PASS' if _q90(all_regs) <= _q90(opc) else 'FAIL'}",
        "",
        "## Counterfactual on ABSTAIN (same rows)",
        "",
    ]
    if ab:
        lines.append("| policy | mean±se | q90 |")
        lines.append("|---|---:|---:|")
        for lab, key in (
            ("plug-in A/B (shipped)", "reg_post_pp"),
            ("oracle A/B", "cf_oracle_reg"),
            ("keep DM", "cf_keep_dm_reg"),
            ("always nll_mlp", "cf_always_nll_reg"),
        ):
            xs = [float(r[key]) for r in ab]
            lines.append(f"| {lab} | {np.mean(xs):+.3f}±{_se(xs):.3f} | {_q90(xs):+.3f} |")
        lines.append("")

    xfer = sum(1 for r in rows if str(r.get("param_transfer_from", "")).strip() not in ("", "None"))
    lines += [
        "## Solidity",
        "",
        f"- Rows with transferred HPO: **{xfer}/{len(rows)}** "
        "(new CRN seeds; knobs from original pool).",
        "- Plug-in $\\hat q$ is a **production-feasible offline proxy** (fit on TRAIN, scored on SELECT). "
        "Agreement with oracle A/B on ABSTAIN is the key validation number above.",
        "- Held-out BCE is recorded for NLL arms (`*_sel_bce`) for future PL-gap / hygiene; "
        "DM has no click head so BCE cannot duel `{DM, NLL}` alone.",
        "",
    ]
    return "\n".join(lines)


def _read_shards(shard_dir: Path, min_schema: int = 1) -> list[dict]:
    rows, seen = [], set()
    for p in sorted(Path(shard_dir).glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("schema", -1)) < min_schema:
                continue
            key = (r["cell"], int(r["seed"]))
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    return rows


def cmd_summarize(args) -> None:
    rows = _read_shards(Path(args.shard_dir), min_schema=1)
    if not rows:
        raise SystemExit(f"no rows under {args.shard_dir}")
    rows.sort(key=lambda r: (r["cell"], int(r["seed"])))
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with Path(args.long_csv).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = summarize_rows(rows) + f"\nLong table: `{args.long_csv}`.\n"
    Path(args.summary_md).write_text(md)
    print(md)


def main() -> None:
    global v1
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    v1 = _load_v1()
    all_cell_names = [c["cell"] for c in v1.MVP_CELLS]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--preset", choices=("harden2", "mvp_rest", "mvp_all", "brier_probe"), default=None)
        p.add_argument("--cells", nargs="+", default=None, choices=all_cell_names)
        p.add_argument("--seeds", type=int, nargs="+", default=None)
        p.add_argument("--bce-mult", type=float, default=BCE_MULT_DEFAULT,
                       help="ABSTAIN ships nll_mlp iff BCE < bce_mult * H(p_select)")
        p.add_argument("--brier-mult", type=float, default=BRIER_MULT_DEFAULT,
                       help="ABSTAIN Brier/MSE analog: ship nll_mlp iff Brier < brier_mult * p(1-p)")
        p.add_argument("--shard-dir", default=str(SHARD_DIR))
        if name == "summarize":
            p.add_argument("--long-csv", default=str(LONG_CSV))
            p.add_argument("--summary-md", default=str(SUMMARY_MD))
        if name == "run":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--num-shards", type=int, default=1)
            p.add_argument("--device", default="cuda")
            p.add_argument("--tau", type=float, default=TAU_DEFAULT)
            p.add_argument("--e-min", type=float, default=200.0)
            p.add_argument("--ess-rule", choices=("frac", "abs", "either"), default="frac")
            p.add_argument("--z", type=float, default=1.0)
            p.add_argument("--kappa", type=float, default=KAPPA_DEFAULT)
            p.add_argument("--boot-b", type=int, default=400)
            p.add_argument("--confirm-size", type=int, default=20_000)
    args = ap.parse_args()
    if args.cmd == "run" and args.shard_dir == str(SHARD_DIR):
        if args.preset == "mvp_rest":
            args.shard_dir = str(OUT / "logs" / "cookbook_v1_mvp_rest_shards")
        elif args.preset == "brier_probe":
            args.shard_dir = str(OUT / "logs" / "cookbook_v1_brier_probe_shards")
    {"plan": cmd_plan, "run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
