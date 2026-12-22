"""Representation trial for ranking, deployment, and estimation.

Questions:
1. When does a better representation improve the outcome, and which outcome moves?
2. Given a representation, which policy should be deployed?
3. How does representation quality change off-policy estimation, and does the
   error stay flat above some signal-kept level?

Each cell logs 100k train rows and 20k evaluation rows from the biased logger.
Banks:
- biased: the vectors the logger used
- affine: supervised affine restore of those vectors toward the clean factors
- clean: the oracle factors

Deployed scores on a bank:
- dot: embedding dot product
- bilinear: logged click model f(u, a) = x^T M a + c
- interaction: logged interaction logistic reward model
- concat: logged concat logistic reward model

Gamma is 0. Seeds 100-104. MovieLens and KuaiRand, both from the mlsize embeddings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from models.models import RegressionModel
from training.embedding_restore_dmdr import _true_softmax_value, ope_fixed_policy
from training.embedding_restore_oracle import apply_affine, fit_affine, taste_slice
from training.run_full_study import build_condition_world
from training.run_policy_convolution import _q_matrix
from training.trainer_trials import (
    _policy_greedy_reward_from_embeddings,
    _policy_temperature,
    _reward_action_context,
    _simulate_from_embedding_policy,
)
from utils.embedding_restore_metrics import restore_metrics
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import _normalized_prior, ensure_exact_env_q_cache, get_train_data

OUT = Path(__file__).resolve().parent
EMB = Path("/home/roee/git-repos/OPC/BPR/embeddings_mlsize")
DATASETS = ("ml", "kuairand")
SEEDS = (100, 101, 102, 103, 104)
N_TRAIN = 100_000
N_OPE = 20_000
KEPT_LEVELS = (0.95, 0.90, 0.85, 0.75, 0.65, 0.50)
FAMILIES = (
    ("warp", "medium/none/none"),
    ("cluster", "none/medium/none"),
    ("vector", "none/none/medium"),
    ("combined", "medium"),
)
EVAL_TEMP_MULT = 1.5


def _cells():
    cells = [("none", "none", None)]
    for family, bias in FAMILIES:
        for kept in KEPT_LEVELS:
            cells.append((family, bias, kept))
    return cells


def _greedy_matrix(dataset, scores: np.ndarray) -> float:
    best = np.asarray(scores).argmax(axis=1)
    prior = _normalized_prior(dataset)
    q = np.asarray(dataset["q_x_a"])
    return float(np.dot(prior, q[np.arange(len(best)), best]))


def _fit_q(dataset, rows, ux, ua, device, features: str) -> np.ndarray:
    model = RegressionModel(
        n_actions=int(dataset["n_actions"]),
        action_context=_reward_action_context(dataset, ua),
        base_model=LogisticRegression(random_state=12345, max_iter=200),
        features=features,
    )
    users = np.asarray(rows["x_idx"], dtype=np.int64)
    model.fit(ux[users], rows["a"], rows["r"], pscore=rows["pscore"])
    return _q_matrix(model, ux, device).detach().cpu().numpy().astype(np.float64)


def _fit_bilinear(ux, ua, rows, seed: int, steps: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Logged click fit of x^T M a + c. Returns user and item vectors whose dot product ranks items."""
    device = torch.device("cpu")
    x = torch.as_tensor(np.asarray(ux, dtype=np.float32), device=device)
    a = torch.as_tensor(np.asarray(ua, dtype=np.float32), device=device)
    users = torch.as_tensor(np.asarray(rows["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(rows["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(rows["r"], dtype=np.float32), device=device)
    dim = x.shape[1]
    M = torch.nn.Parameter(torch.eye(dim, device=device))
    c = torch.nn.Parameter(torch.tensor(0.0, device=device))
    opt = torch.optim.Adam([M, c], lr=0.05)
    rng = np.random.default_rng(derive_seed(seed, "bilinear_logged", steps))
    n = int(users.shape[0])
    batch = min(1024, n)
    for _ in range(int(steps)):
        idx = torch.as_tensor(rng.integers(0, n, size=batch), device=device)
        xu = x[users[idx]]
        pos = ((xu @ M) * a[actions[idx]]).sum(dim=1) + c
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pos, rewards[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        user_vec = (x @ M).cpu().numpy().astype(np.float32)
        item_vec = a.cpu().numpy().astype(np.float32)
    return user_vec, item_vec


def _bank_vectors(cx, ca, bx, ba):
    Au, bu = fit_affine(bx, cx)
    Aa, b_a = fit_affine(ba, ca)
    return {
        "biased": (bx, ba),
        "affine": (apply_affine(bx, Au, bu), apply_affine(ba, Aa, b_a)),
        "clean": (cx, ca),
    }


def run_cell(dataset_name, seed, family, bias, kept, device) -> list[dict]:
    opts = {} if kept is None else {"bias_kept_target": float(kept)}
    seed_everything(seed)
    dataset, _, _, label = build_condition_world(
        dataset_name, EMB, bias, 0.05, seed, world_options=opts,
    )
    ensure_exact_env_q_cache(dataset)
    cx, ca, bx, ba = taste_slice(dataset)
    geo_b = restore_metrics(cx, ca, bx, ba, biased_x=bx, biased_a=ba, nn_queries=128, seed=seed)
    banks = _bank_vectors(cx, ca, bx, ba)
    geo_a = restore_metrics(
        cx, ca, banks["affine"][0], banks["affine"][1],
        biased_x=bx, biased_a=ba, nn_queries=128, seed=seed,
    )

    clean_world, _, _, _ = build_condition_world(dataset_name, EMB, "none", 0.05, seed)
    t_common = float(EVAL_TEMP_MULT) * float(_policy_temperature(clean_world))
    t_log = float(_policy_temperature(dataset))
    t_near = float(EVAL_TEMP_MULT) * t_log

    n_logs = N_TRAIN + N_OPE
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "repr_three_questions", dataset_name, label, n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), N_TRAIN, sim, np.arange(N_TRAIN), bx)
    ope = get_train_data(int(dataset["n_actions"]), N_OPE, sim, np.arange(N_TRAIN, n_logs), bx)
    truth_q = np.asarray(dataset["q_x_a"], dtype=np.float64)
    signal_kept = float(dataset.get("world", {}).get("signal_kept", 1.0 if family == "none" else np.nan))

    true_logger = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], t_log)
    true_near = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], t_near)
    true_clean = _true_softmax_value(dataset, cx, ca, t_common)
    greedy_clean = float(_policy_greedy_reward_from_embeddings(dataset, cx, ca))

    rows = []
    q_for_ope = {}
    for bank, (ux, ua) in banks.items():
        g1 = float(restore_metrics(cx, ca, ux, ua, nn_queries=64, seed=seed)["G1_score_corr"])
        greedy_dot = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
        soft_dot = float(_true_softmax_value(dataset, ux, ua, t_common))
        q_int = _fit_q(dataset, train, ux, ua, device, "interaction")
        q_cat = _fit_q(dataset, train, ux, ua, device, "concat")
        bil_u, bil_a = _fit_bilinear(ux, ua, train, derive_seed(seed, dataset_name, label, bank))
        q_for_ope[bank] = torch.as_tensor(q_int, dtype=torch.float32, device=device)
        rows.append({
            "dataset": dataset_name,
            "seed": seed,
            "family": family,
            "bias": label,
            "kept_target": kept if kept is not None else np.nan,
            "signal_kept": signal_kept,
            "G1_biased": float(geo_b["G1_score_corr"]),
            "G1_affine": float(geo_a["G1_score_corr"]),
            "bank": bank,
            "G1_bank": g1,
            "greedy_clean": greedy_clean,
            "greedy_dot": greedy_dot,
            "softmax_dot": soft_dot,
            "greedy_bilinear": _greedy_matrix(dataset, bil_u @ bil_a.T),
            "greedy_interaction": _greedy_matrix(dataset, q_int),
            "greedy_concat": _greedy_matrix(dataset, q_cat),
            "catalog_mae_interaction": float(np.mean(np.abs(q_int - truth_q))),
            "catalog_mae_concat": float(np.mean(np.abs(q_cat - truth_q))),
            "logging_temperature": t_log,
            "common_eval_temperature": t_common,
            "true_logging_value": true_logger,
            "true_near_value": true_near,
            "true_clean_eval_value": true_clean,
            "n_train": N_TRAIN,
            "n_ope": N_OPE,
            "gamma": 0.0,
        })

    # Estimation uses the biased logger's rows. The reward model is fit on the biased bank
    # a learner actually has, and again on the clean bank as the representation ceiling.
    policies = (
        ("logger", dataset["our_x"], dataset["our_a"], t_log, true_logger),
        ("near_1.5T", dataset["our_x"], dataset["our_a"], t_near, true_near),
        ("clean_eval", cx, ca, t_common, true_clean),
    )
    for policy, ux_pol, ua_pol, temperature, true_v in policies:
        for q_bank in ("biased", "clean"):
            est = ope_fixed_policy(
                dataset, ope, q_for_ope[q_bank], device,
                ux_pol=ux_pol, ua_pol=ua_pol, temperature=temperature, true_v=true_v,
            )
            rows.append({
                "dataset": dataset_name,
                "seed": seed,
                "family": family,
                "bias": label,
                "kept_target": kept if kept is not None else np.nan,
                "signal_kept": signal_kept,
                "G1_biased": float(geo_b["G1_score_corr"]),
                "G1_affine": float(geo_a["G1_score_corr"]),
                "bank": f"ope_{q_bank}",
                "policy": policy,
                "true_v": true_v,
                "dm": est["dm"],
                "snips": est["snips"],
                "dr": est["dr"],
                "dm_abs_err": est["dm_abs_err"],
                "snips_abs_err": est["snips_abs_err"],
                "dr_abs_err": est["dr_abs_err"],
                "ess": est["ess"],
                "logged_mean": float(np.mean(ope["r"])),
                "n_train": N_TRAIN,
                "n_ope": N_OPE,
                "gamma": 0.0,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    enable_determinism()
    device = torch.device("cpu")
    datasets = ("ml",) if args.smoke else DATASETS
    seeds = (100,) if args.smoke else SEEDS
    cells = [("none", "none", None), ("warp", "medium/none/none", 0.75)] if args.smoke else _cells()
    out_csv = OUT / ("trial_smoke.csv" if args.smoke else "trial.csv")
    rows = []
    for dataset_name in datasets:
        for seed in seeds:
            for family, bias, kept in cells:
                cell_rows = run_cell(dataset_name, seed, family, bias, kept, device)
                rows.extend(cell_rows)
                deploy = next(r for r in cell_rows if r.get("bank") == "biased")
                print(
                    f"{dataset_name} seed {seed} {deploy['bias']}: "
                    f"greedy biased {deploy['greedy_dot']:.4f} clean {deploy['greedy_clean']:.4f} "
                    f"G1 {deploy['G1_biased']:.3f} affine G1 {deploy['G1_affine']:.3f}",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(out_csv, index=False)
    (OUT / ("trial_smoke_meta.json" if args.smoke else "trial_meta.json")).write_text(json.dumps({
        "datasets": list(datasets),
        "seeds": list(seeds),
        "kept_levels": list(KEPT_LEVELS),
        "families": [f for f, _ in FAMILIES],
        "banks": ["biased", "affine", "clean"],
        "models": ["dot", "bilinear", "interaction", "concat"],
        "n_train": N_TRAIN,
        "n_ope": N_OPE,
        "gamma": 0.0,
    }, indent=2) + "\n")
    print(f"wrote {out_csv} rows={len(rows)}")


if __name__ == "__main__":
    main()
