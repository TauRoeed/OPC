#!/usr/bin/env python3
"""Off-policy cookbook v1 trial runner — PROTOCOL_DRAFT_offpolicy_cookbook.md §2 flowchart on the §4 MVP grid.

HOW TO LAUNCH
-------------
Full pipeline (matched-mlp64 HPO fill, then 4 GPU workers, then summary):

    bash artifacts/full_study/misspec_experiment/run_offpolicy_cookbook_trial.sh

Pieces (run from repo root; inside ``opc:gpu`` set PYTHONPATH=/app):

    python artifacts/full_study/misspec_experiment/run_offpolicy_cookbook_trial.py plan
    CUDA_VISIBLE_DEVICES=0 python .../run_offpolicy_cookbook_trial.py run --shard 0 --num-shards 4
    python .../run_offpolicy_cookbook_trial.py summarize

``run`` is resumable: finished (cell, seed) rows in the shard JSONL are skipped.

WALL TIME (RTX PRO 6000 ×4, measured 2026-12-12)
------------------------------------------------
* No new HPO here. Each arm is ONE retrain of its locked best-HPO config (F4 trials CSV median 0.9–1.8 s
  per trial at N=100k). Measured: 7 s (N=6.25k) to 15–25 s (N=100k) per (cell, seed), setup ≈3–4 s.
* MVP grid = 8 cells × 10 seeds = 80 rows → ≈5–6 min on 4 GPUs (wave 1, 30 rows: 2 min 10 s).
* Matched mlp64 HPO fill (``run_cookbook_v1_mvp.sh``, 20 trials × {nll,opc,dm} × 10 seeds per tag):
  ≈4.5–5 min per tag on 4 GPUs (F4 mlp64 tag: 6.7 min on 2 GPUs); the 6 tags wave 2 needs ≈ 30 min.

WHAT IT DOES (per cell × seed)
------------------------------
Splits: TRAIN = nested train@N (CRN with Paper A/B + snips_ship_rule); SELECT = the 20k val split
(study HPO already used it to pick each arm's trial); CONFIRM = a FRESH 20k logged sample from the same
logger (never seen by HPO or the duel).
Arms retrained on TRAIN: linear {nll, dm, opc}; mlp64 {nll, dm, opc} (matched-mlp64 HPO params when an
mlp64 run exists for that seed, else the arm's linear params — recorded in ``*_param_src``).
Flowchart (§2):
  3. Stage-1 duel DM vs OPC on SELECT, hybrid ESS trust (greedy-∞ SNIPS if ESS/N ≥ τ else soft SNIPS
     clip:10). ABSTAIN if |Δ| ≤ z·se (paired bootstrap, z=1) → ship DM + A/B flag.
  4. CONFIRM: winner vs loser on CONFIRM; sign flip → ABSTAIN.
  5. OPC confirmed → REGIME=DR; exactly one mlp64 widen + re-duel vs incumbent OPC.
  6. DM confirmed → Δ_ETO = S_DM − S_NLL on SELECT. HYGIENE if Δ_ETO > 0 and Δ_ETO ≥ κ·(S_DM − S_OPC)
     (κ=0.5): ship linear DM, no widen. Else CAPACITY: ladder linear→mlp64 with ETO_mlp64 + OPC twin;
     OPC_mlp64 winning flips to DR.
  Re-duel = challenger vs incumbent, same ABSTAIN rule + CONFIRM; best SELECT challenger that clears ships.
Scoring: true greedy CTR from the simulator. Post-action regret vs the 3-arm+widened oracle
(max over all 6 arms); q90 reported separately on F (bias=none) and N (bias=high) panels.

TODO before LOCK (not implemented here)
---------------------------------------
* mlp256 third rung (protocol: SoftAND γ=2 + one R* cell only). ``run_cookbook_v1_mvp.sh`` already
  HPOs ``cookbook_v1_softand_g2_high_mlp256``; wire it as rung 3 when the ladder plateaus check is defined.
* Absolute-value stop ("both arms ≪ richer-class ref → ABSTAIN, class broken"): no reference value defined.
* Stage-2 NLL-twin recovery on noise cells (§2 6d) is reported (``nll_leftover_pp``) but not acted on.
* Ship margin of ≥0.25 pp alternative to the paired-boot z rule (S1) is not implemented.
* DM HPO is selected on its own q̂ value (study ``select_estimator=dm``), OPC on DR ci_low; only the NLL
  twin is selected on supervised val NLL (protocol S4). OPC/DM inner-HPO is not supervised.
* Full 120-run grid (pass bar 1 is defined on it) — this runner covers only the 8-cell MVP.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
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
_SHIP = _HERE / "run_snips_ship_rule.py"
OUT = Path("artifacts/full_study/misspec_experiment")
SHARD_DIR = OUT / "logs" / "cookbook_v1_shards"
LONG_CSV = OUT / "cookbook_v1_long.csv"
SUMMARY_MD = OUT / "cookbook_v1_SUMMARY.md"

LIN_ARMS = ("nll", "dm", "opc")
WIDE_ARMS = ("nll_mlp64", "dm_mlp64", "opc_mlp64")
ETO_FAMILY = ("nll", "dm", "nll_mlp64", "dm_mlp64")
OPC_FAMILY = ("opc", "opc_mlp64")
MLP_HIDDEN = 64
SCHEMA = 3  # LOCK doctrine: CAPACITY⇒nll_mlp (no OPC); ABSTAIN⇒BCE A/B
BCE_MULT = 0.95

SEEDS_F = list(range(320, 330))
SEEDS_N310 = list(range(310, 320))
SEEDS_N300 = list(range(300, 310))

# Gemini MVP 8-cell spanning set (§4). panel F = bias none, N = bias high.
# mlp_tags: matched-mlp64 HPO sources tried in order (cookbook_v1_* are filled by run_cookbook_v1_mvp.sh).
MVP_CELLS = [
    dict(cell="W0_smallN", src="F1_g0_n6250", panel="F", family="none", gamma=0.0, n=6250, bias="none",
         seeds=SEEDS_F, lin_tag="audit_g0_biasnone_nll_opc_dm",
         mlp_tags=("cookbook_v1_g0_none_mlp64",)),
    dict(cell="W0_midN", src="F1_g0_n100k", panel="F", family="none", gamma=0.0, n=100_000, bias="none",
         seeds=SEEDS_F, lin_tag="audit_g0_biasnone_nll_opc_dm",
         mlp_tags=("cookbook_v1_g0_none_mlp64",)),
    dict(cell="SA_null", src="F3_softand_g0.5", panel="F", family="softand", gamma=0.5, n=100_000,
         bias="none", seeds=SEEDS_F, lin_tag="nov_geom_softand_g0.5_biasnone",
         mlp_tags=("cookbook_v1_softand_g05_none_mlp64",)),
    dict(cell="SA_capflip", src="F4_softand_g2_high", panel="N", family="softand", gamma=2.0, n=100_000,
         bias="high", seeds=SEEDS_N300, lin_tag="cookbook_f4_softand_g2_lin",
         mlp_tags=("cookbook_f4_softand_g2_mlp64",)),
    dict(cell="Rstar_persist", src="F2_rstar_g1.0", panel="F", family="rstar", gamma=1.0, n=100_000,
         bias="none", seeds=SEEDS_F, lin_tag="struct_rstar_v2_g1.0_biasnone_nll_opc_dm",
         mlp_tags=("cookbook_v1_rstar_g1_none_mlp64",)),
    dict(cell="Rstar_high", src="N5_high_rstar_g0.5", panel="N", family="rstar", gamma=0.5, n=100_000,
         bias="high", seeds=SEEDS_N300, lin_tag="nlres_p1_rstar_g0.5",
         mlp_tags=("cookbook_v1_rstar_g05_high_mlp64", "nlres_cap_rstar_g0.5_mlp64")),
    dict(cell="Noise_high", src="N1_high_g0", panel="N", family="none", gamma=0.0, n=100_000, bias="high",
         seeds=SEEDS_N310, lin_tag="nlres_p1_softand_g0",
         mlp_tags=("cookbook_v1_g0_high_mlp64", "nlres_cap_softand_g0_mlp64")),
    dict(cell="ST_lowESS", src="N3_high_st_g0.5", panel="N", family="softthresh", gamma=0.5, n=100_000,
         bias="high", seeds=SEEDS_N310, lin_tag="nlres_p1_st15_g0.5",
         mlp_tags=("cookbook_v1_st_g05_high_mlp64", "nlres_cap_st15_g0.5_mlp64")),
]
CELL_BY_NAME = {c["cell"]: c for c in MVP_CELLS}


def _load_ship_module():
    spec = importlib.util.spec_from_file_location("snips_ship_rule", _SHIP)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def all_jobs(cells: list[str] | None, seeds: list[int] | None) -> list[tuple[str, int]]:
    jobs = []
    for c in MVP_CELLS:
        if cells and c["cell"] not in cells:
            continue
        for s in (seeds if seeds is not None else c["seeds"]):
            jobs.append((c["cell"], int(s)))
    return jobs


# --------------------------------------------------------------------------- params

def _finished_run_dir(ship, tag: str, seed: int) -> Path:
    """Seed dir of a study tag, only once that seed (or the whole tag) finished — never mid-HPO trials."""
    d = ship.find_run_dir(tag, seed)
    if not ((d / "summary_metrics.csv").exists() or (d.parent / "all_summary_metrics.csv").exists()):
        raise FileNotFoundError(f"{d} not finished yet")
    return d


def resolve_params(ship, cell: dict, seed: int) -> dict[str, tuple[dict, str]]:
    """arm -> (best-HPO params, source tag). mlp arms fall back to the same method's linear params."""
    out: dict[str, tuple[dict, str]] = {}
    lin_dir = _finished_run_dir(ship, cell["lin_tag"], seed)
    for m in LIN_ARMS:
        out[m] = (ship.load_best_params(lin_dir, m, cell["n"]), cell["lin_tag"])
    for m in LIN_ARMS:
        arm = f"{m}_mlp64"
        for tag in cell["mlp_tags"]:
            try:
                d = _finished_run_dir(ship, tag, seed)
                out[arm] = (ship.load_best_params(d, m, cell["n"]), tag)
                break
            except (FileNotFoundError, RuntimeError):
                continue
        else:
            out[arm] = (dict(out[m][0]), "linear_fallback")
    return out


# --------------------------------------------------------------------------- training

def train_arm(dataset, train_data, scores_t, params: dict, seed: int, method: str, device, *,
              train_size: int, transform: str, hidden: int):
    """``run_snips_ship_rule.train_arm`` with a selectable policy transform (linear | linear+mlp).

    Returns ``(ux, ua, diverged, click_bias)``; ``click_bias`` is set only for NLL arms.
    """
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
    except RuntimeError as e:  # same policy as the study: keep last finite params, flag it
        if "non-finite" not in str(e):
            raise
        diverged = True
    model.eval()
    ux, ua = model.get_params()
    bias = None if model.click_bias is None else float(model.click_bias.detach().cpu())
    return (ux.detach().cpu().numpy().astype(np.float32),
            ua.detach().cpu().numpy().astype(np.float32), diverged, bias)


def _heldout_bce(ux, ua, click_bias, data: dict, chunk: int = 8192) -> float:
    if click_bias is None:
        return float("nan")
    users = np.asarray(data["x_idx"], dtype=np.int64)
    actions = np.asarray(data["a"], dtype=np.int64)
    r = np.asarray(data["r"], dtype=np.float64)
    xw, aw = np.asarray(ux, np.float32), np.asarray(ua, np.float32)
    total, n = 0.0, 0
    for s in range(0, len(users), chunk):
        e = min(len(users), s + chunk)
        z = np.sum(xw[users[s:e]] * aw[actions[s:e]], axis=1).astype(np.float64) + float(click_bias)
        total += float(np.sum(np.maximum(z, 0) - z * r[s:e] + np.log1p(np.exp(-np.abs(z)))))
        n += e - s
    return total / max(n, 1)


def _bernoulli_bce(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


def _abstain_bce_pick(bce_mlp: float, click_rate: float, *, family: str, bias: str,
                      bce_mult: float = BCE_MULT) -> str:
    """LOCK ABSTAIN rule: well-spec → DM; else BCE < mult·H(p)."""
    if str(family) == "none" and str(bias) == "none":
        return "dm"
    return "nll_mlp64" if float(bce_mlp) < float(bce_mult) * _bernoulli_bce(click_rate) else "dm"


# --------------------------------------------------------------------------- OPE

def _snips(w: np.ndarray, r: np.ndarray) -> float:
    sw = float(w.sum())
    return float((w * r).sum() / sw) if sw > 0 else float("nan")


def _ess(w: np.ndarray) -> float:
    w2 = float(np.dot(w, w))
    return float(w.sum()) ** 2 / w2 if w2 > 0 else 0.0


def arm_ope(ship, dataset, data, ux, ua, clip: float) -> dict:
    from training.trainer_trials import _batched_pi_at_logged_actions, _policy_temperature

    users = np.asarray(data["x_idx"], dtype=np.int64)
    actions = np.asarray(data["a"], dtype=np.int64)
    rewards = np.asarray(data["r"], dtype=np.float64)
    ps = np.maximum(np.asarray(data["pscore"], dtype=np.float64), 1e-12)
    pi = _batched_pi_at_logged_actions(ux, ua, users, actions, policy_temperature=_policy_temperature(dataset))
    pi_g = ship.greedy_pi_at_logged(ux, ua, users, actions)
    w_soft = np.minimum(pi / ps, float(clip))
    w_ginf = pi_g / ps
    n = max(len(rewards), 1)
    gess = _ess(w_ginf)
    return dict(w_soft=w_soft, w_ginf=w_ginf, r=rewards,
                soft=_snips(w_soft, rewards), ginf=_snips(w_ginf, rewards),
                gess_abs=gess, gess_frac=gess / n, soft_ess_frac=_ess(w_soft) / n,
                gmatch=float(pi_g.mean()))


class Scorer:
    """Hybrid-ESS SNIPS (hyb002): greedy-∞ SNIPS when ESS is trusted, else soft SNIPS clip:M."""

    def __init__(self, tau: float, e_min: float, rule: str, z: float, boot_b: int):
        self.tau, self.e_min, self.rule, self.z, self.boot_b = tau, e_min, rule, z, boot_b

    def trusted(self, a: dict) -> bool:
        frac_ok = a["gess_frac"] >= self.tau
        abs_ok = a["gess_abs"] >= self.e_min
        return {"frac": frac_ok, "abs": abs_ok, "either": frac_ok or abs_ok}[self.rule]

    def score(self, a: dict) -> float:
        return a["ginf"] if self.trusted(a) else a["soft"]

    def weights(self, a: dict) -> np.ndarray:
        return a["w_ginf"] if self.trusted(a) else a["w_soft"]

    def duel(self, a: dict, b: dict, rng: np.random.Generator) -> dict:
        """Δ = S_a − S_b; paired bootstrap se on shared rows; ABSTAIN if |Δ| ≤ z·se."""
        wa, wb, r = self.weights(a), self.weights(b), a["r"]
        n = len(r)
        deltas = np.empty(self.boot_b, dtype=np.float64)
        for i in range(self.boot_b):
            idx = rng.integers(0, n, n)
            rr = r[idx]
            deltas[i] = _snips(wa[idx], rr) - _snips(wb[idx], rr)
        delta = self.score(a) - self.score(b)
        se = float(np.std(deltas, ddof=1))
        return dict(delta=float(delta), se=se, boot_mean=float(np.mean(deltas)),
                    abstain=bool(abs(delta) <= self.z * se))


# --------------------------------------------------------------------------- one cell × seed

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
    ship = _load_ship_module()
    cell = CELL_BY_NAME[cell_name]
    n = int(cell["n"])
    kind, spec = ship.SPECS[cell["family"]]
    params = resolve_params(ship, cell, seed)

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
    t_setup = time.perf_counter() - t0

    sel, conf, true, click_bias = {}, {}, {}, {}
    click_rate = float(np.mean(np.asarray(select_data["r"], dtype=np.float64)))
    bce_null = _bernoulli_bce(click_rate)
    row = dict(cell=cell_name, src_cell=cell["src"], panel=cell["panel"], family=cell["family"],
               bias=cell["bias"], gamma=float(cell["gamma"]), train_size=n, seed=int(seed),
               select_click_rate=click_rate, bce_null=bce_null, bce_mult=BCE_MULT,
               bce_thr=BCE_MULT * bce_null)
    for arm in LIN_ARMS + WIDE_ARMS:
        method = arm.split("_")[0]
        wide = arm.endswith("_mlp64")
        p, src = params[arm]
        ux, ua, div, cb = train_arm(
            dataset, train_data, scores_t, p, seed, method, device, train_size=n,
            transform="linear+mlp" if wide else "linear", hidden=MLP_HIDDEN,
        )
        sel[arm] = arm_ope(ship, dataset, select_data, ux, ua, ship.CLIP_M)
        conf[arm] = arm_ope(ship, dataset, confirm_data, ux, ua, ship.CLIP_M)
        true[arm] = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
        click_bias[arm] = cb
        row.update({
            f"{arm}_true": true[arm], f"{arm}_param_src": src, f"{arm}_hpo_trial": p["trial_number"],
            f"{arm}_hpo_n": p["hpo_train_size"], f"{arm}_study_true": p["study_greedy"],
            f"{arm}_diverged": int(div),
            f"{arm}_sel_soft": sel[arm]["soft"], f"{arm}_sel_ginf": sel[arm]["ginf"],
            f"{arm}_sel_gess_frac": sel[arm]["gess_frac"], f"{arm}_sel_gess_abs": sel[arm]["gess_abs"],
            f"{arm}_conf_soft": conf[arm]["soft"], f"{arm}_conf_ginf": conf[arm]["ginf"],
            f"{arm}_conf_gess_frac": conf[arm]["gess_frac"],
            f"{arm}_sel_bce": _heldout_bce(ux, ua, cb, select_data),
        })

    sc = Scorer(args.tau, args.e_min, args.ess_rule, args.z, args.boot_b)
    for arm in sel:
        row[f"{arm}_sel_hyb"] = sc.score(sel[arm])
        row[f"{arm}_conf_hyb"] = sc.score(conf[arm])
    rng = lambda *lab: np.random.default_rng(derive_seed(seed, "cookbook_v1_boot", cell_name, *lab))

    def confirmed(w: str, l: str) -> bool:
        return sc.score(conf[w]) - sc.score(conf[l]) > 0

    def ladder(incumbent: str, challengers: tuple[str, ...]) -> tuple[str, dict]:
        ranked = sorted(challengers, key=lambda c: sc.score(sel[c]), reverse=True)
        info = dict(ladder_best_chal=ranked[0], ladder_tried=0)
        for c in ranked:
            d = sc.duel(sel[c], sel[incumbent], rng("ladder", incumbent, c))
            info["ladder_tried"] += 1
            if c == ranked[0]:
                info.update(ladder_best_delta=d["delta"], ladder_best_se=d["se"],
                            ladder_best_abstain=int(d["abstain"]), ladder_best_confirm=int(confirmed(c, incumbent)))
            if d["delta"] > 0 and not d["abstain"] and confirmed(c, incumbent):
                return c, info
        return incumbent, info

    # Stage 1: DM vs OPC
    d1 = sc.duel(sel["dm"], sel["opc"], rng("stage1"))
    row.update(s1_delta=d1["delta"], s1_se=d1["se"], s1_boot_mean=d1["boot_mean"],
               s1_abstain=int(d1["abstain"]))
    s1_point = "dm" if d1["delta"] >= 0 else "opc"
    row["s1_point_pick"] = s1_point
    alt = {r: Scorer(args.tau, args.e_min, r, args.z, args.boot_b) for r in ("frac", "abs")}
    for r, s in alt.items():
        row[f"s1_point_pick_ess_{r}"] = "dm" if s.score(sel["dm"]) >= s.score(sel["opc"]) else "opc"

    widened, ab_flag, conf_flip = 0, 0, 0
    delta_eto = sc.score(sel["dm"]) - sc.score(sel["nll"])
    delta_eto_soft = sel["dm"]["soft"] - sel["nll"]["soft"]
    nll_ok = float(sel["nll"]["gess_frac"]) >= float(args.tau)
    ladder_info: dict = {}
    # LOCK doctrine (schema 3): CAPACITY ⇒ nll_mlp (no OPC re-duel);
    # ABSTAIN ⇒ well-spec keep DM else BCE < 0.95·H(p) among {dm, nll_mlp}.
    loser = "opc" if s1_point == "dm" else "dm"
    if d1["abstain"] or not confirmed(s1_point, loser):
        conf_flip = int(not d1["abstain"])
        ab_flag = 1
        stage1_ship = "dm"
        ship_arm = _abstain_bce_pick(
            float(row["nll_mlp64_sel_bce"]), click_rate,
            family=cell["family"], bias=cell["bias"],
        )
        regime = "ABSTAIN_AB_BCE"
        widened = int(ship_arm == "nll_mlp64")
        row["ab_bce_pick"] = ship_arm
    elif s1_point == "opc":
        stage1_ship, widened = "opc", 0
        ship_arm = "opc"
        d_w = sc.duel(sel["opc_mlp64"], sel["opc"], rng("dr_widen"))
        if d_w["delta"] > 0 and not d_w["abstain"] and confirmed("opc_mlp64", "opc"):
            ship_arm, widened = "opc_mlp64", 1
        regime = "DR"
        ladder_info = dict(ladder_best_chal="opc_mlp64", ladder_tried=1)
        row["ab_bce_pick"] = ""
    else:
        stage1_ship = "dm"
        gap = d1["delta"]
        if nll_ok and delta_eto > 0 and delta_eto >= args.kappa * gap:
            regime, ship_arm = "HYGIENE", "dm"
        else:
            # CAPACITY: ship widened NLL; do not SNIPS-duel OPC
            regime, ship_arm, widened = "CAPACITY_NLL", "nll_mlp64", 1
        row["ab_bce_pick"] = ""
    row.update(ladder_info)
    row.update(regime=regime, stage1_ship=stage1_ship, ship=ship_arm, widened=widened, ab_flag=ab_flag,
               confirm_flip=conf_flip, delta_eto=delta_eto, delta_eto_soft=delta_eto_soft)
    # AW variant kept as diagnostic only (old SNIPS ladder); primary ship is LOCK doctrine above.
    ship_aw = ship_arm
    if str(regime).startswith("ABSTAIN"):
        ship_aw, _ = ladder("dm", WIDE_ARMS)
    row["ship_aw"] = ship_aw

    v_lin3 = max(true[a] for a in LIN_ARMS)
    v_post = max(true.values())
    row.update(
        oracle_lin3=max(LIN_ARMS, key=lambda a: true[a]),
        oracle_post=max(true, key=lambda a: true[a]),
        oracle2_lin="opc" if true["opc"] >= true["dm"] else "dm",
        v_lin3=v_lin3, v_post=v_post, v_ship=true[ship_arm],
        reg_post_pp=100 * (v_post - true[ship_arm]),
        reg_lin3_pp=100 * (v_lin3 - true[ship_arm]),
        reg_post_aw_pp=100 * (v_post - true[ship_aw]),
        reg_lin3_aw_pp=100 * (v_lin3 - true[ship_aw]),
        reg_stage1_post_pp=100 * (v_post - true[stage1_ship]),
        reg_always_opc_post_pp=100 * (v_post - true["opc"]),
        reg_always_dm_post_pp=100 * (v_post - true["dm"]),
        reg_always_nll_post_pp=100 * (v_post - true["nll"]),
        reg_oracle_lin3_post_pp=100 * (v_post - v_lin3),
        reg_always_opc_lin3_pp=100 * (v_lin3 - true["opc"]),
        reg_always_dm_lin3_pp=100 * (v_lin3 - true["dm"]),
        ladder_lift_pp=100 * (true[ship_arm] - true[stage1_ship]),
        nll_leftover_pp=100 * max(0.0, true["nll"] - max(true["opc"], true["dm"])),
        mlp_eto_beats_lin_opc=int(max(true["nll_mlp64"], true["dm_mlp64"]) > true["opc"]),
        false_dm_stage1=int(stage1_ship == "dm" and true["opc"] > true["dm"]),
    )
    row.update(schema=SCHEMA, t_setup_s=t_setup, t_total_s=time.perf_counter() - t0, device=str(args.device),
               ess_rule=args.ess_rule, tau=args.tau, e_min=args.e_min, z=args.z, kappa=args.kappa,
               boot_b=args.boot_b, confirm_size=args.confirm_size)
    return row


# --------------------------------------------------------------------------- CLI: plan / run / summarize

def cmd_plan(args) -> None:
    ship = _load_ship_module()
    jobs = all_jobs(args.cells, args.seeds)
    src_counts: Counter = Counter()
    print(f"{len(jobs)} jobs")
    for cell_name, seed in jobs:
        try:
            p = resolve_params(ship, CELL_BY_NAME[cell_name], seed)
            srcs = {a: s for a, (_, s) in p.items()}
            for a, s in srcs.items():
                src_counts[(cell_name, a, s)] += 1
        except Exception as e:  # noqa: BLE001 — plan is a dry-run report
            print(f"  MISSING {cell_name} seed={seed}: {e}")
    for (c, a, s), k in sorted(src_counts.items()):
        print(f"  {c:14s} {a:10s} <- {s} ({k} seeds)")


def cmd_run(args) -> None:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    jobs = all_jobs(args.cells, args.seeds)
    mine = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    path = shard_dir / f"shard_{args.shard}.jsonl"
    # Any shard counts: waves with different cell subsets shard the job list differently.
    done = {(r["cell"], int(r["seed"])) for r in _read_shards(shard_dir) if r.get("schema", 1) >= SCHEMA}
    todo = [j for j in mine if j not in done]
    print(f"[shard {args.shard}/{args.num_shards}] {len(mine)} jobs, {len(done)} done, {len(todo)} to run",
          flush=True)
    for cell_name, seed in todo:
        print(f"... {cell_name} seed={seed}", flush=True)
        row = one_job(cell_name, seed, args)
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"done {cell_name} seed={seed} regime={row['regime']} ship={row['ship']} "
              f"oracle_post={row['oracle_post']} reg_post={row['reg_post_pp']:+.3f}pp "
              f"t={row['t_total_s']:.0f}s (setup {row['t_setup_s']:.0f}s)", flush=True)


def _q(xs, q) -> float:
    return float(np.quantile(np.asarray(xs, dtype=np.float64), q)) if len(xs) else float("nan")


def m(xs) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


def _pass_bars(rows, by, ship_k, reg_post_k, reg_lin3_k) -> list[tuple[str, bool, str]]:
    """§4 pass bars for one routing variant. Bar 1 is defined on the 120-run grid; here MVP only."""
    tests = []
    mean_lin3 = m([r[reg_lin3_k] for r in rows])
    tests.append(("P1 mean regret vs 3-arm linear oracle ≤0.50 (MVP, not 120-grid)", mean_lin3 <= 0.50,
                  f"{mean_lin3:+.3f}"))
    cb, ao, ad = (m([r[k] for r in rows]) for k in
                  (reg_post_k, "reg_always_opc_post_pp", "reg_always_dm_post_pp"))
    tests.append(("P2 beats always-OPC and always-DM (mean post regret)", cb < ao and cb < ad,
                  f"cook {cb:+.3f} / OPC {ao:+.3f} / DM {ad:+.3f}"))
    rs = by.get("Rstar_persist", [])
    if rs:
        rate = m([r[ship_k] in OPC_FAMILY for r in rs])
        reg = m([r[reg_lin3_k] for r in rs])
        tests.append(("P3 R* OPC-family ship ≥80% & reg ≤0.15", rate >= 0.8 and reg <= 0.15,
                      f"OPC {100*rate:.0f}% reg {reg:+.3f}"))
    rs = by.get("SA_null", [])
    if rs:
        reg = m([r[reg_lin3_k] for r in rs])
        tests.append(("P4 SoftAND γ=0.5 reg ≤0.25", reg <= 0.25, f"{reg:+.3f}"))
    rs = by.get("SA_capflip", [])
    if rs:
        eto_wide = sum(r[ship_k] in ("nll_mlp64", "dm_mlp64") for r in rs)
        beat = sum(r["mlp_eto_beats_lin_opc"] for r in rs)
        tests.append(("P5/F4 SoftAND γ=2 ships widened ETO ≥7/10", eto_wide >= math.ceil(0.7 * len(rs)),
                      f"{eto_wide}/{len(rs)} (true mlp-ETO>lin-OPC {beat}/{len(rs)})"))
    hard = [r for r in rows if (r["panel"] == "N" or r["gamma"] > 0) and r[ship_k] in ETO_FAMILY]
    # false-DM: an ETO-family ship where linear OPC (any OPC rung) had higher true value
    fd_lin = [int(r["opc_true"] > r[f"{r[ship_k]}_true"]) for r in hard]
    fd_any = [int(max(r[f"{a}_true"] for a in OPC_FAMILY) > r[f"{r[ship_k]}_true"]) for r in hard]
    fd = m(fd_lin) if hard else 0.0
    tests.append(("HARD false-DM on residual/N DM-ships ≤15% (vs lin OPC; any-rung OPC)", fd <= 0.15,
                  f"{100*fd:.0f}% ({sum(fd_lin)}/{len(hard)}); any-rung {100*m(fd_any) if hard else 0:.0f}%"))
    return tests


def summarize_rows(rows: list[dict]) -> str:
    L = [
        "# Cookbook v1 — MVP trial (PROTOCOL_DRAFT_offpolicy_cookbook §2/§4)",
        "",
        f"n={len(rows)} (cell × seed). SELECT = 20k val (also used by study HPO); CONFIRM = fresh 20k logs.",
        f"Duel: hybrid ESS trust rule={rows[0]['ess_rule']} τ={rows[0]['tau']} E_min={rows[0]['e_min']}; "
        f"ABSTAIN |Δ|≤{rows[0]['z']}·se (paired boot B={rows[0]['boot_b']}); HYGIENE κ={rows[0]['kappa']}.",
        "Regret = true greedy CTR pp vs **post oracle** = best of {nll,dm,opc} ∪ {nll,dm,opc}_mlp64.",
        "",
        "## Primary: post-action regret by panel (pp)",
        "",
        "| panel | n | cookbook mean | **cookbook q90** | AW mean | AW q90 | stage-1 only q90 | always-OPC q90 | "
        "always-DM q90 | always-NLL q90 | best-linear q90 | false-DM (vs lin OPC) | ABSTAIN% | widened% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel in ("F", "N", "all"):
        rs = rows if panel == "all" else [r for r in rows if r["panel"] == panel]
        if not rs:
            continue
        dm_ships = [r for r in rs if r["ship"] in ETO_FAMILY]
        fd_lin = [int(r["opc_true"] > r[f"{r['ship']}_true"]) for r in dm_ships]
        fd = m(fd_lin) if dm_ships else float("nan")
        L.append(
            f"| {panel} | {len(rs)} | {m([r['reg_post_pp'] for r in rs]):+.3f} | "
            f"**{_q([r['reg_post_pp'] for r in rs], 0.9):+.3f}** | "
            f"{m([r['reg_post_aw_pp'] for r in rs]):+.3f} | {_q([r['reg_post_aw_pp'] for r in rs], 0.9):+.3f} | "
            f"{_q([r['reg_stage1_post_pp'] for r in rs], 0.9):+.3f} | "
            f"{_q([r['reg_always_opc_post_pp'] for r in rs], 0.9):+.3f} | "
            f"{_q([r['reg_always_dm_post_pp'] for r in rs], 0.9):+.3f} | "
            f"{_q([r['reg_always_nll_post_pp'] for r in rs], 0.9):+.3f} | "
            f"{_q([r['reg_oracle_lin3_post_pp'] for r in rs], 0.9):+.3f} | "
            f"{100*fd:.0f}% ({sum(fd_lin)}/{len(dm_ships)}) | "
            f"{100*m([r['ab_flag'] for r in rs]):.0f}% | {100*m([r['widened'] for r in rs]):.0f}% |"
        )

    L += ["", "## By cell", "",
          "| cell | panel | n | regimes | ships | reg_post mean | q90 | AW reg_post mean | reg_lin3 mean | "
          "always-OPC | always-DM | ladder lift (widened) | NLL leftover |",
          "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by = defaultdict(list)
    for r in rows:
        by[r["cell"]].append(r)
    for c in [x["cell"] for x in MVP_CELLS]:
        rs = by.get(c)
        if not rs:
            continue
        wid = [r["ladder_lift_pp"] for r in rs if r["widened"]]
        L.append(
            f"| {c} | {rs[0]['panel']} | {len(rs)} | {dict(Counter(r['regime'] for r in rs))} | "
            f"{dict(Counter(r['ship'] for r in rs))} | {m([r['reg_post_pp'] for r in rs]):+.3f} | "
            f"{_q([r['reg_post_pp'] for r in rs], 0.9):+.3f} | {m([r['reg_post_aw_pp'] for r in rs]):+.3f} | "
            f"{m([r['reg_lin3_pp'] for r in rs]):+.3f} | "
            f"{m([r['reg_always_opc_post_pp'] for r in rs]):+.3f} | "
            f"{m([r['reg_always_dm_post_pp'] for r in rs]):+.3f} | "
            f"{(f'{m(wid):+.3f} (n={len(wid)})') if wid else '—'} | "
            f"{m([r['nll_leftover_pp'] for r in rs]):+.3f} |"
        )

    s1 = m([r["s1_point_pick_ess_frac"] != r["s1_point_pick_ess_abs"] for r in rows])
    L += ["", "## Pass bars", "", "| bar | primary (§2 node 3) | AW (ABSTAIN still widens) |", "|---|---|---|"]
    prim = _pass_bars(rows, by, "ship", "reg_post_pp", "reg_lin3_pp")
    aw = _pass_bars(rows, by, "ship_aw", "reg_post_aw_pp", "reg_lin3_aw_pp")
    for (name, ok, det), (_, ok2, det2) in zip(prim, aw):
        L.append(f"| {name} | {'PASS' if ok else 'FAIL'} {det} | {'PASS' if ok2 else 'FAIL'} {det2} |")
    hyg = [r for r in rows if r["regime"] == "HYGIENE"]
    wid = [r for r in rows if r["widened"]]
    missed = [r for r in wid if r["ship"] == r["stage1_ship"]
              and max(r[f"{a}_true"] for a in WIDE_ARMS) > r[f"{r['stage1_ship']}_true"]]
    L += ["", "## Diagnostics", ""]
    for p in ("F", "N"):
        rs = [r for r in rows if r["panel"] == p]
        if rs:
            L.append(f"- Stage-1 power ({p}): median |Δ| {np.median([abs(r['s1_delta']) for r in rs]):.4f} vs "
                     f"median boot se {np.median([r['s1_se'] for r in rs]):.4f}.")
    if hyg:
        L.append(f"- HYGIENE rows where true NLL ≥ DM (Δ_ETO sign wrong; NLL scored by soft SNIPS, T2/T3): "
                 f"{sum(r['nll_true'] >= r['dm_true'] for r in hyg)}/{len(hyg)}; "
                 f"NLL_mlp64 > shipped DM: {sum(r['nll_mlp64_true'] > r['dm_true'] for r in hyg)}/{len(hyg)}.")
    if wid:
        L.append(f"- Widened rows where a wide arm was truly better but the re-duel kept the incumbent: "
                 f"{len(missed)}/{len(wid)}.")
    L.append(f"- Post oracle arm counts: {dict(Counter(r['oracle_post'] for r in rows))}.")
    L += [
        "",
        f"ESS rule sensitivity: Stage-1 point pick differs between ESS/N≥τ and ESS≥E_min on {100*s1:.0f}% of rows.",
        f"mlp params from linear fallback: "
        f"{sum(r[f'{a}_param_src'] == 'linear_fallback' for r in rows for a in WIDE_ARMS)} arm-rows "
        f"of {len(rows) * len(WIDE_ARMS)}.",
        f"Wall: median {np.median([r['t_total_s'] for r in rows]):.0f}s per cell×seed "
        f"(setup {np.median([r['t_setup_s'] for r in rows]):.0f}s).",
        "",
    ]
    return "\n".join(L)


def _read_shards(shard_dir: Path) -> list[dict]:
    """All finished rows, one per (cell, seed) preferring the newest schema; tolerates a half-written line."""
    rows: dict[tuple[str, int], dict] = {}
    for p in sorted(shard_dir.glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = (r["cell"], int(r["seed"]))
            if k not in rows or r.get("schema", 1) >= rows[k].get("schema", 1):
                rows[k] = r
    return list(rows.values())


def cmd_summarize(args) -> None:
    shard_dir = Path(args.shard_dir)
    rows = _read_shards(shard_dir)
    if not rows:
        raise SystemExit(f"no rows under {shard_dir}")
    order = {c["cell"]: i for i, c in enumerate(MVP_CELLS)}
    rows.sort(key=lambda r: (order.get(r["cell"], 99), r["seed"]))
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    long_csv, summary_md = Path(args.long_csv), Path(args.summary_md)
    with long_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = summarize_rows(rows) + f"\nLong table: `{long_csv}`.\n"
    summary_md.write_text(md)
    print(md)


def main() -> None:
    # run_snips_ship_rule and the study use repo-relative paths (BPR/, artifacts/).
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--cells", nargs="+", default=None, choices=[c["cell"] for c in MVP_CELLS])
        p.add_argument("--seeds", type=int, nargs="+", default=None)
        p.add_argument("--shard-dir", default=str(SHARD_DIR))
        if name == "summarize":
            p.add_argument("--long-csv", default=str(LONG_CSV))
            p.add_argument("--summary-md", default=str(SUMMARY_MD))
        if name == "run":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--num-shards", type=int, default=1)
            p.add_argument("--device", default="cuda")
            p.add_argument("--tau", type=float, default=0.02, help="ESS/N trust threshold (hyb002)")
            p.add_argument("--e-min", type=float, default=200.0, help="absolute ESS trust threshold")
            p.add_argument("--ess-rule", choices=("frac", "abs", "either"), default="frac")
            p.add_argument("--z", type=float, default=1.0, help="ABSTAIN if |Δ| ≤ z·se")
            p.add_argument("--kappa", type=float, default=0.5, help="HYGIENE if Δ_ETO ≥ κ·(S_DM−S_OPC)")
            p.add_argument("--boot-b", type=int, default=400)
            p.add_argument("--confirm-size", type=int, default=20_000)
    args = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
