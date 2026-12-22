"""Locked representation trial.

Protocol: PROTOCOL_LOCKED.md
The logger stays on the biased vectors. The learned bank is a logged affine restore.
Oracle banks are ceilings. Every deployable score source is valued as greedy and as
softmax at one common temperature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from models.models import RegressionModel
from training.embedding_restore_logged import _fit_scale_offset, fit_logged_restore, holdout_bce_brier
from training.embedding_restore_oracle import apply_affine, fit_affine, taste_slice
from training.run_full_study import build_condition_world
from training.run_policy_convolution import _q_matrix
from training.trainer_trials import (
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
SEEDS = tuple(range(100, 110))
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
BILINEAR_STEPS = 400
BILINEAR_EVAL_EVERY = 20


def _cells():
    cells = [("none", "none", None)]
    for family, bias in FAMILIES:
        for kept in KEPT_LEVELS:
            cells.append((family, bias, kept))
    return cells


def _scores_dot(ux, ua) -> np.ndarray:
    return np.asarray(ux, dtype=np.float64) @ np.asarray(ua, dtype=np.float64).T


def _greedy(dataset, scores: np.ndarray) -> float:
    best = np.asarray(scores).argmax(axis=1)
    prior = _normalized_prior(dataset)
    q = np.asarray(dataset["q_x_a"], dtype=np.float64)
    return float(np.dot(prior, q[np.arange(len(best)), best]))


def _softmax_value(dataset, scores: np.ndarray, temperature: float) -> float:
    prior = _normalized_prior(dataset)
    q = np.asarray(dataset["q_x_a"], dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    t = max(float(temperature), 1e-8)
    total = 0.0
    for u0 in range(0, scores.shape[0], 256):
        u1 = min(scores.shape[0], u0 + 256)
        logits = scores[u0:u1] / t
        logits -= logits.max(axis=1, keepdims=True)
        pi = np.exp(logits)
        pi /= pi.sum(axis=1, keepdims=True)
        total += float(np.dot(prior[u0:u1], (pi * q[u0:u1]).sum(axis=1)))
    return total


def _fit_interaction(dataset, rows, ux, ua, device) -> tuple[np.ndarray, np.ndarray]:
    model = RegressionModel(
        n_actions=int(dataset["n_actions"]),
        action_context=_reward_action_context(dataset, ua),
        base_model=LogisticRegression(random_state=12345, max_iter=200),
        features="interaction",
    )
    users = np.asarray(rows["x_idx"], dtype=np.int64)
    model.fit(ux[users], rows["a"], rows["r"], pscore=rows["pscore"])
    q = _q_matrix(model, ux, device).detach().cpu().numpy().astype(np.float64)
    q = np.clip(q, 1e-6, 1.0 - 1e-6)
    logits = np.log(q) - np.log(1.0 - q)
    return q, logits


def _bilinear_nll(x, a, M, c, users, actions, rewards) -> float:
    xu = x[users]
    logits = ((xu @ M) * a[actions]).sum(axis=1) + c
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    r = np.asarray(rewards, dtype=np.float64)
    return float(-np.mean(r * np.log(p) + (1.0 - r) * np.log(1.0 - p)))


def _fit_bilinear(ux, ua, rows, seed: int) -> tuple[np.ndarray, float]:
    """Logged bilinear fit. Keeps the holdout-NLL checkpoint, and step 0 is eligible."""
    x = np.asarray(ux, dtype=np.float64)
    a = np.asarray(ua, dtype=np.float64)
    users = np.asarray(rows["x_idx"], dtype=np.int64)
    actions = np.asarray(rows["a"], dtype=np.int64)
    rewards = np.asarray(rows["r"], dtype=np.float64)
    rng = np.random.default_rng(derive_seed(seed, "bilinear_split"))
    order = rng.permutation(len(users))
    n_hold = max(1, int(round(0.2 * len(users))))
    hold, fit = order[:n_hold], order[n_hold:]

    device = torch.device("cpu")
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    at = torch.as_tensor(a, dtype=torch.float32, device=device)
    ut = torch.as_tensor(users[fit], dtype=torch.int64, device=device)
    act = torch.as_tensor(actions[fit], dtype=torch.int64, device=device)
    rt = torch.as_tensor(rewards[fit], dtype=torch.float32, device=device)
    dim = x.shape[1]
    M = torch.nn.Parameter(torch.eye(dim, device=device))
    c = torch.nn.Parameter(torch.tensor(0.0, device=device))
    opt = torch.optim.Adam([M, c], lr=0.03)

    def snapshot():
        return M.detach().cpu().numpy().astype(np.float64), float(c.detach().cpu())

    best_M, best_c = snapshot()
    best_nll = _bilinear_nll(x, a, best_M, best_c, users[hold], actions[hold], rewards[hold])
    batch = min(1024, len(fit))
    train_rng = np.random.default_rng(derive_seed(seed, "bilinear_batches"))
    for step in range(1, BILINEAR_STEPS + 1):
        idx = torch.as_tensor(train_rng.integers(0, len(fit), size=batch), device=device)
        xu = xt[ut[idx]]
        logits = ((xu @ M) * at[act[idx]]).sum(dim=1) + c
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, rt[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % BILINEAR_EVAL_EVERY == 0 or step == BILINEAR_STEPS:
            cur_M, cur_c = snapshot()
            nll = _bilinear_nll(x, a, cur_M, cur_c, users[hold], actions[hold], rewards[hold])
            if nll < best_nll:
                best_nll, best_M, best_c = nll, cur_M, cur_c
    scores = (x @ best_M) @ a.T + best_c
    return scores, best_nll


def _score_sd(scores: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    return float(np.median(scores.std(axis=1)))


def _matched_temperature(scores: np.ndarray, ref_scores: np.ndarray, t_star: float) -> float:
    ref = max(_score_sd(ref_scores), 1e-8)
    return float(t_star) * max(_score_sd(scores), 1e-8) / ref


def _logged_bank(bx, ba, rows, seed: int):
    """Fit the logged restore and keep it only when holdout click NLL beats identity."""
    users = np.asarray(rows["x_idx"], dtype=np.int64)
    actions = np.asarray(rows["a"], dtype=np.int64)
    rewards = np.asarray(rows["r"], dtype=np.float64)
    pscores = np.asarray(rows["pscore"], dtype=np.float64)
    rng = np.random.default_rng(derive_seed(seed, "logged_restore_holdout"))
    order = rng.permutation(len(users))
    n_hold = max(1, int(round(0.2 * len(users))))
    hold, fit = order[:n_hold], order[n_hold:]
    model = fit_logged_restore(
        bx, ba, users[fit], actions[fit], rewards[fit], pscores[fit],
        objective="nll", seed=seed, device="cpu",
    )
    lx, la = model.materialize(bx, ba, "cpu")
    lx = np.asarray(lx, dtype=np.float32)
    la = np.asarray(la, dtype=np.float32)

    def hold_nll(ux, ua):
        scores = (np.asarray(ux, dtype=np.float64)[users[hold]] * np.asarray(ua, dtype=np.float64)[actions[hold]]).sum(axis=1)
        scale, offset = _fit_scale_offset(scores, rewards[hold])
        bce, _ = holdout_bce_brier(scores, rewards[hold], scale, offset)
        return float(bce)

    identity_nll = hold_nll(bx, ba)
    restore_nll = hold_nll(lx, la)
    if restore_nll < identity_nll:
        return lx, la, True, identity_nll, restore_nll
    return np.asarray(bx, dtype=np.float32), np.asarray(ba, dtype=np.float32), False, identity_nll, restore_nll


def _random_bank(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, float(np.std(clean)), size=clean.shape).astype(np.float32)


def _ope(dataset, ope, q_hat: np.ndarray, scores: np.ndarray, temperature: float, true_v: float) -> dict:
    users = np.asarray(ope["x_idx"], dtype=np.int64)
    actions = np.asarray(ope["a"], dtype=np.int64)
    rewards = np.asarray(ope["r"], dtype=np.float64)
    pscore = np.asarray(ope["pscore"], dtype=np.float64)
    t = max(float(temperature), 1e-8)
    scores = np.asarray(scores, dtype=np.float64)
    q_hat = np.asarray(q_hat, dtype=np.float64)
    pi_logged = np.empty(len(users), dtype=np.float64)
    for s in range(0, len(users), 1024):
        e = min(len(users), s + 1024)
        logits = scores[users[s:e]] / t
        logits -= logits.max(axis=1, keepdims=True)
        pi = np.exp(logits)
        pi /= pi.sum(axis=1, keepdims=True)
        pi_logged[s:e] = pi[np.arange(e - s), actions[s:e]]
    w = pi_logged / np.maximum(pscore, 1e-12)
    snips = float(np.sum(w * rewards) / max(float(np.sum(w)), 1e-12))
    ess = float(np.sum(w) ** 2 / max(float(np.sum(w ** 2)), 1e-12))
    prior_users, counts = np.unique(users, return_counts=True)
    dm_acc = 0.0
    for s in range(0, len(prior_users), 256):
        ids = prior_users[s:s + 256]
        logits = scores[ids] / t
        logits -= logits.max(axis=1, keepdims=True)
        pi = np.exp(logits)
        pi /= pi.sum(axis=1, keepdims=True)
        dm_acc += float((counts[s:s + 256] * (pi * q_hat[ids]).sum(axis=1)).sum())
    dm = dm_acc / max(len(users), 1)
    q_a = q_hat[users, actions]
    dr = float(dm + np.mean(w * (rewards - q_a)))
    return {
        "dm": dm,
        "snips": snips,
        "dr": dr,
        "true_v": float(true_v),
        "dm_abs_err": abs(dm - true_v),
        "snips_abs_err": abs(snips - true_v),
        "dr_abs_err": abs(dr - true_v),
        "ess": ess,
    }


def run_cell(dataset_name, seed, family, bias, kept, device) -> list[dict]:
    opts = {} if kept is None else {"bias_kept_target": float(kept)}
    seed_everything(seed)
    dataset, _, _, label = build_condition_world(
        dataset_name, EMB, bias, 0.05, seed, world_options=opts,
    )
    ensure_exact_env_q_cache(dataset)
    cx, ca, bx, ba = taste_slice(dataset)
    clean_world, _, _, _ = build_condition_world(dataset_name, EMB, "none", 0.05, seed)
    t_star = float(EVAL_TEMP_MULT) * float(_policy_temperature(clean_world))
    t_log = float(_policy_temperature(dataset))
    t_near = float(EVAL_TEMP_MULT) * t_log

    n_logs = N_TRAIN + N_OPE
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "repr_locked", dataset_name, label, n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), N_TRAIN, sim, np.arange(N_TRAIN), bx)
    ope = get_train_data(int(dataset["n_actions"]), N_OPE, sim, np.arange(N_TRAIN, n_logs), bx)
    truth_q = np.asarray(dataset["q_x_a"], dtype=np.float64)
    signal_kept = float(dataset.get("world", {}).get("signal_kept", 1.0 if family == "none" else np.nan))

    lx, la, restore_kept, identity_nll, restore_nll = _logged_bank(
        bx, ba, train, derive_seed(seed, dataset_name, label, "logged"),
    )
    Au, bu = fit_affine(bx, cx)
    Aa, b_a = fit_affine(ba, ca)
    rng = np.random.default_rng(derive_seed(seed, dataset_name, label, "random_bank"))
    banks = {
        "biased": (bx, ba),
        "logged": (np.asarray(lx, dtype=np.float32), np.asarray(la, dtype=np.float32)),
        "oracle_affine": (apply_affine(bx, Au, bu), apply_affine(ba, Aa, b_a)),
        "clean": (cx, ca),
        "random": (_random_bank(cx, rng), _random_bank(ca, rng)),
    }

    base = {
        "dataset": dataset_name,
        "seed": seed,
        "family": family,
        "bias": label,
        "kept_target": kept if kept is not None else np.nan,
        "signal_kept": signal_kept,
        "logging_temperature": t_log,
        "common_temperature": t_star,
        "n_train": N_TRAIN,
        "n_ope": N_OPE,
        "gamma": 0.0,
        "restore_kept": bool(restore_kept),
        "restore_identity_holdout_nll": identity_nll,
        "restore_candidate_holdout_nll": restore_nll,
    }
    rows = []
    fitted = {}
    ref_dots = _scores_dot(bx, ba)
    for bank, (ux, ua) in banks.items():
        g1 = float(restore_metrics(cx, ca, ux, ua, nn_queries=64, seed=seed)["G1_score_corr"])
        dot = _scores_dot(ux, ua)
        q_int, logit_int = _fit_interaction(dataset, train, ux, ua, device)
        vector_key = hashlib.sha1(
            np.ascontiguousarray(ux).tobytes() + np.ascontiguousarray(ua).tobytes()
        ).hexdigest()[:16]
        bil, bil_nll = _fit_bilinear(
            ux, ua, train, derive_seed(seed, dataset_name, label, vector_key, "bilinear"),
        )
        fitted[bank] = {"q": q_int, "dot": dot, "interaction": logit_int, "bilinear": bil}
        for source, scores in (("dot", dot), ("interaction", logit_int), ("bilinear", bil)):
            temperature = _matched_temperature(scores, ref_dots, t_star)
            rows.append({
                **base,
                "row_kind": "deploy",
                "bank": bank,
                "score_source": source,
                "G1_bank": g1,
                "greedy": _greedy(dataset, scores),
                "softmax": _softmax_value(dataset, scores, temperature),
                "softmax_temperature": temperature,
                "catalog_mae": float(np.mean(np.abs(q_int - truth_q))) if source == "interaction" else np.nan,
                "bilinear_holdout_nll": bil_nll if source == "bilinear" else np.nan,
            })

    logger_scores = _scores_dot(dataset["our_x"], dataset["our_a"])
    policies = [
        ("logger", logger_scores, t_log),
        ("near", logger_scores, t_near),
        ("clean_eval", _scores_dot(cx, ca), t_star),
        ("deployed_biased_dot", fitted["biased"]["dot"], _matched_temperature(fitted["biased"]["dot"], ref_dots, t_star)),
        ("deployed_biased_interaction", fitted["biased"]["interaction"], _matched_temperature(fitted["biased"]["interaction"], ref_dots, t_star)),
        ("deployed_logged_dot", fitted["logged"]["dot"], _matched_temperature(fitted["logged"]["dot"], ref_dots, t_star)),
        ("deployed_logged_interaction", fitted["logged"]["interaction"], _matched_temperature(fitted["logged"]["interaction"], ref_dots, t_star)),
    ]
    for policy, scores, temperature in policies:
        true_v = _softmax_value(dataset, scores, temperature)
        for q_bank in ("biased", "logged"):
            est = _ope(dataset, ope, fitted[q_bank]["q"], scores, temperature, true_v)
            rows.append({
                **base,
                "row_kind": "ope",
                "bank": q_bank,
                "policy": policy,
                "logged_mean": float(np.mean(ope["r"])),
                **est,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--catalog-arm", action="store_true")
    args = parser.parse_args()
    enable_determinism()
    device = torch.device("cpu")
    if args.smoke:
        datasets, seeds = ("ml",), (100,)
        cells = [("none", "none", None), ("warp", "medium/none/none", 0.75)]
        out_csv = OUT / "locked_smoke.csv"
    else:
        datasets, seeds, cells = DATASETS, SEEDS, _cells()
        out_csv = OUT / "locked_trial.csv"
    rows = []
    done_keys = set()
    if out_csv.exists() and not args.smoke:
        prev = pd.read_csv(out_csv)
        if len(prev):
            rows = prev.to_dict("records")
            for rec in rows:
                kept = rec.get("kept_target")
                kept_key = None if pd.isna(kept) else float(kept)
                done_keys.add((rec["dataset"], int(rec["seed"]), rec["family"], kept_key))
            print(f"resuming with {len(done_keys)} finished cells", flush=True)
    t0 = time.time()
    done = len(done_keys)
    total = len(datasets) * len(seeds) * len(cells)
    for dataset_name in datasets:
        for seed in seeds:
            for family, bias, kept in cells:
                kept_key = None if kept is None else float(kept)
                if (dataset_name, int(seed), family, kept_key) in done_keys:
                    continue
                cell_rows = run_cell(dataset_name, seed, family, bias, kept, device)
                rows.extend(cell_rows)
                done += 1
                deploy = next(
                    r for r in cell_rows
                    if r.get("row_kind") == "deploy" and r.get("bank") == "biased" and r.get("score_source") == "dot"
                )
                logged = next(
                    r for r in cell_rows
                    if r.get("row_kind") == "deploy" and r.get("bank") == "logged" and r.get("score_source") == "dot"
                )
                elapsed = time.time() - t0
                rate = elapsed / done
                remain = rate * (total - done)
                print(
                    f"{dataset_name} seed {seed} {deploy['bias']}: "
                    f"dot greedy biased {deploy['greedy']:.4f} logged {logged['greedy']:.4f} "
                    f"G1 biased {deploy['G1_bank']:.3f} logged {logged['G1_bank']:.3f} "
                    f"cell {done}/{total} eta_h {remain/3600:.2f}",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(out_csv, index=False)
    (OUT / ("locked_smoke_meta.json" if args.smoke else "locked_trial_meta.json")).write_text(json.dumps({
        "protocol": "PROTOCOL_LOCKED.md",
        "datasets": list(datasets),
        "seeds": list(seeds),
        "kept_levels": list(KEPT_LEVELS),
        "families": [f for f, _ in FAMILIES],
        "banks": ["biased", "logged", "oracle_affine", "clean", "random"],
        "score_sources": ["dot", "interaction", "bilinear"],
        "n_train": N_TRAIN,
        "n_ope": N_OPE,
        "gamma": 0.0,
        "elapsed_s": time.time() - t0,
    }, indent=2) + "\n")
    print(f"wrote {out_csv} rows={len(rows)} elapsed_h={(time.time()-t0)/3600:.2f}")


if __name__ == "__main__":
    main()
