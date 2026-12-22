"""DM / DR restore of embedding banks, then Phase 3 consumers.

Restore objectives use only logged rows plus a reward model fit on those rows.
No negative mining / BPR sampled negatives.

  - ``dm``: maximize sum_a π(a|u) qhat(u, a) for the softmax policy on restored scores
  - ``dr``: DM + harmonic IPS correction on logged (r − qhat)

Phase 3 freezes each bank and scores:
  - G1 geometry
  - D1 holdout BCE of a linear click model
  - D2 SNIPS/DR of the logger, qhat refit on this bank; MSE to true logger value
  - D3 PC-DR with kNN on this bank's items; MSE to true logger value

Usage:
  python -m training.embedding_restore_dmdr \\
    --datasets ml --emb-dir BPR/embeddings_mlsize \\
    --out artifacts/full_study/misspec_experiment/embedding_restore_phase3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from models.custom_losses import DMPolicyLoss, DRPolicyLoss
from models.models import RegressionModel
from models.policy_convolution import item_knn, logging_neighbor_mean, pc_dr_loss
from training.embedding_restore_logged import (
    AffineRestore,
    _fit_scale_offset,
    _split_logs,
    d1_linear_q,
    fit_logged_restore,
)
from training.embedding_restore_oracle import oracle_restore_row, taste_slice
from training.run_full_study import build_condition_world
from training.run_policy_convolution import _q_matrix
from training.trainer_trials import (
    _policy_greedy_reward_from_embeddings,
    _policy_reward_from_embeddings,
    _policy_temperature,
    _reward_action_context,
    _simulate_from_embedding_policy,
)
from utils.embedding_restore_metrics import pairwise_scores, restore_metrics
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import get_train_data

DEFAULT_STEPS = 1500
DEFAULT_BATCH = 512
DEFAULT_LR = 3e-3
HARMONIC = 0.1
PC_K = 16
N_TRAIN = 100_000
N_OPE = 20_000


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit_qhat_bank(dataset, rows, ux: np.ndarray, ua: np.ndarray, device: torch.device) -> torch.Tensor:
    """Interaction logistic qhat on the given bank; returns (n_users, n_items)."""
    action_context = _reward_action_context(dataset, ua)
    model = RegressionModel(
        n_actions=int(dataset["n_actions"]),
        action_context=action_context,
        base_model=LogisticRegression(random_state=12345, max_iter=200),
        features="interaction",
    )
    users = np.asarray(rows["x_idx"], dtype=np.int64)
    model.fit(ux[users], rows["a"], rows["r"], pscore=rows["pscore"])
    return _q_matrix(model, ux, device)


def fit_qhat_score(bx: np.ndarray, ba: np.ndarray, rows, device: torch.device) -> torch.Tensor:
    """Naive qhat: 1-d logistic on the *biased* logger scores. Catalog q = σ(s·x̃·ã + c)."""
    users = np.asarray(rows["x_idx"], dtype=np.int64)
    actions = np.asarray(rows["a"], dtype=np.int64)
    scores = (np.asarray(bx, dtype=np.float64)[users] * np.asarray(ba, dtype=np.float64)[actions]).sum(axis=1)
    scale, offset = _fit_scale_offset(scores, rows["r"])
    full = pairwise_scores(bx, ba)
    z = np.clip(float(scale) * full + float(offset), -30.0, 30.0)
    q = 1.0 / (1.0 + np.exp(-z))
    return torch.as_tensor(q, dtype=torch.float32, device=device)


def _policy_logits(model: AffineRestore, bx_t, ba_t, users, temperature: float) -> torch.Tensor:
    xu = model.users(bx_t[users])
    xa = model.items(ba_t)
    return (xu @ xa.T) / max(float(temperature), 1e-8)


def fit_policy_restore(
    bx: np.ndarray,
    ba: np.ndarray,
    users: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    pscores: np.ndarray,
    q_rows: torch.Tensor,
    *,
    objective: str,
    temperature: float,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH,
    lr: float = DEFAULT_LR,
    seed: int = 0,
    device=None,
) -> AffineRestore:
    """Train identity-started affine maps with DM or DR policy loss. No sampled negatives."""
    objective = str(objective).lower()
    if objective not in ("dm", "dr"):
        raise ValueError(f"policy restore objective must be dm or dr, got {objective!r}")
    device = torch.device(device or _device())
    seed_everything(derive_seed(seed, "policy_restore", objective))
    model = AffineRestore(int(bx.shape[1])).to(device)
    bx_t = torch.as_tensor(np.asarray(bx, dtype=np.float32), device=device)
    ba_t = torch.as_tensor(np.asarray(ba, dtype=np.float32), device=device)
    u = torch.as_tensor(np.asarray(users, dtype=np.int64), device=device)
    a = torch.as_tensor(np.asarray(actions, dtype=np.int64), device=device)
    r = torch.as_tensor(np.asarray(rewards, dtype=np.float32), device=device)
    p = torch.as_tensor(np.asarray(pscores, dtype=np.float32), device=device)
    q_rows = q_rows.to(device)
    dm_loss = DMPolicyLoss(use_log_trick=False)
    dr_loss = DRPolicyLoss(use_log_trick=False, weights=f"harmonic:{HARMONIC}")
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    n = int(u.shape[0])
    bs = min(int(batch_size), n)
    rng = np.random.default_rng(derive_seed(seed, "policy_restore_batches", objective))
    model.train()
    for _ in range(int(steps)):
        idx = torch.as_tensor(rng.integers(0, n, size=bs), device=device)
        logits = _policy_logits(model, bx_t, ba_t, u[idx], temperature)
        pi = torch.softmax(logits, dim=1)
        q = q_rows[u[idx]]
        if objective == "dm":
            loss = dm_loss(p[idx], q, pi, r[idx], a[idx])
        else:
            loss = dr_loss(p[idx], q, pi, r[idx], a[idx])
        loss = loss + 1e-4 * (
            model.delta_u.pow(2).mean() + model.delta_a.pow(2).mean()
            + model.bias_u.pow(2).mean() + model.bias_a.pow(2).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def _pi_at_logged(ux, ua, users, actions, temperature: float) -> np.ndarray:
    users = np.asarray(users, dtype=np.int64)
    actions = np.asarray(actions, dtype=np.int64)
    ux = np.asarray(ux, dtype=np.float64)
    ua = np.asarray(ua, dtype=np.float64)
    t = max(float(temperature), 1e-8)
    out = np.empty(len(users), dtype=np.float64)
    for s in range(0, len(users), 1024):
        e = min(len(users), s + 1024)
        logits = (ux[users[s:e]] @ ua.T) / t
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        out[s:e] = p[np.arange(e - s), actions[s:e]]
    return out


def _true_softmax_value(dataset, ux, ua, temperature: float) -> float:
    """Exact V of softmax(x·a / T). Policy constructor uses the dataset logger temperature."""
    t_log = max(_policy_temperature(dataset), 1e-8)
    t = max(float(temperature), 1e-8)
    scale = float(np.sqrt(t_log / t))
    return float(_policy_reward_from_embeddings(
        dataset,
        np.asarray(ux, dtype=np.float32) * scale,
        np.asarray(ua, dtype=np.float32) * scale,
    ))


def ope_fixed_policy(
    dataset, ope, q_full: torch.Tensor, device: torch.device,
    *, ux_pol, ua_pol, temperature: float, true_v: float,
) -> dict[str, float]:
    """SNIPS / DM / DR of a frozen softmax policy. qhat comes from this bank."""
    users = np.asarray(ope["x_idx"], dtype=np.int64)
    actions = np.asarray(ope["a"], dtype=np.int64)
    rewards = np.asarray(ope["r"], dtype=np.float64)
    pscore = np.asarray(ope["pscore"], dtype=np.float64)
    pi_e = _pi_at_logged(ux_pol, ua_pol, users, actions, temperature)
    w = pi_e / np.maximum(pscore, 1e-12)
    snips = float(np.sum(w * rewards) / max(float(np.sum(w)), 1e-12))
    ess = float(np.sum(w) ** 2 / max(float(np.sum(w ** 2)), 1e-12))
    q_a = q_full[torch.as_tensor(users, device=device), torch.as_tensor(actions, device=device)]
    q_a = q_a.detach().cpu().numpy().astype(np.float64)
    n = len(users)
    prior_users, counts = np.unique(users, return_counts=True)
    ux64 = np.asarray(ux_pol, dtype=np.float64)
    ua64 = np.asarray(ua_pol, dtype=np.float64)
    q_np = q_full.detach().cpu().numpy().astype(np.float64)
    t = max(float(temperature), 1e-8)
    dm_acc = 0.0
    for s in range(0, len(prior_users), 256):
        ids = prior_users[s:s + 256]
        logits = (ux64[ids] @ ua64.T) / t
        logits -= logits.max(axis=1, keepdims=True)
        pi = np.exp(logits)
        pi /= pi.sum(axis=1, keepdims=True)
        dm_acc += float((counts[s:s + 256] * (pi * q_np[ids]).sum(axis=1)).sum())
    dm = dm_acc / max(n, 1)
    dr = float(dm + np.mean(w * (rewards - q_a)))
    return {
        "snips": snips,
        "dm": dm,
        "dr": dr,
        "true_v": float(true_v),
        "snips_abs_err": abs(snips - true_v),
        "dr_abs_err": abs(dr - true_v),
        "dm_abs_err": abs(dm - true_v),
        "ess": ess,
    }


def pc_ope_logger(dataset, ope, ux, ua, q_full, device: torch.device, k: int = PC_K) -> dict[str, float]:
    """PC-DR of the logger. Item kNN and μ̄ come from this bank; policy logits stay the logger."""
    knn = item_knn(ua, int(k), device=device)
    # logging neighborhood mass uses the logger scores, not the restored policy
    mu = logging_neighbor_mean(
        dataset["our_x"], dataset["our_a"], ope["x_idx"], ope["a"], knn,
        _policy_temperature(dataset), device=device,
    )
    users = torch.as_tensor(np.asarray(ope["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(ope["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(ope["r"], dtype=np.float32), device=device)
    mu_t = torch.as_tensor(np.asarray(mu, dtype=np.float32), device=device)
    knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
    ux_t = torch.as_tensor(np.asarray(dataset["our_x"], dtype=np.float32), device=device)
    ua_t = torch.as_tensor(np.asarray(dataset["our_a"], dtype=np.float32), device=device)
    t = max(_policy_temperature(dataset), 1e-8)
    total = 0.0
    n = int(users.shape[0])
    with torch.no_grad():
        for s in range(0, n, 1024):
            e = min(n, s + 1024)
            logits = (ux_t[users[s:e]] @ ua_t.T) / t
            # pc_dr_loss returns negative DR value
            total += float((-pc_dr_loss(
                logits, actions[s:e], rewards[s:e], q_full[users[s:e]], mu_t[s:e], knn_t,
                harmonic_lambda=HARMONIC,
            )) * (e - s))
    pc = total / max(n, 1)
    true_v = float(_policy_reward_from_embeddings(dataset, dataset["our_x"], dataset["our_a"]))
    knn_clean = item_knn(np.asarray(dataset["env"].emb_a, dtype=np.float32)[:, : ua.shape[1]], int(k), device=device)
    overlap = float(np.mean([
        len(set(knn[i].tolist()) & set(knn_clean[i].tolist())) / float(k)
        for i in range(knn.shape[0])
    ]))
    return {
        "pc_dr": pc,
        "pc_abs_err": abs(pc - true_v),
        "knn_overlap_clean": overlap,
        "true_logger_v": true_v,
    }


EVAL_TEMP_MULT = 1.5  # frozen smoother policy on biased scores; not the restore bank


def _consumer_row(dataset, ope, ux, ua, train, hold_users, hold_actions, hold_r, train_users, train_actions, train_r, device, *, true_logger_v, true_eval_v, eval_temp):
    q_full = fit_qhat_bank(dataset, train, ux, ua, device)
    d1_scores = pairwise_scores(ux, ua)
    d1 = d1_linear_q(
        d1_scores[train_users, train_actions], train_r,
        d1_scores[hold_users, hold_actions], hold_r,
    )
    d2 = ope_fixed_policy(
        dataset, ope, q_full, device,
        ux_pol=dataset["our_x"], ua_pol=dataset["our_a"],
        temperature=_policy_temperature(dataset), true_v=true_logger_v,
    )
    d2e = ope_fixed_policy(
        dataset, ope, q_full, device,
        ux_pol=dataset["our_x"], ua_pol=dataset["our_a"],
        temperature=eval_temp, true_v=true_eval_v,
    )
    d3 = pc_ope_logger(dataset, ope, ux, ua, q_full, device)
    greedy = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
    return d1, d2, d2e, d3, greedy


def run_cell(dataset, *, label: str, seed: int, n_train: int, n_ope: int, steps: int, nn_queries: int, device):
    cx, ca, bx, ba = taste_slice(dataset)
    n_logs = int(n_train) + int(n_ope)
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "restore_dmdr_logs", n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), n_train, sim, np.arange(n_train), bx)
    ope = get_train_data(int(dataset["n_actions"]), n_ope, sim, np.arange(n_train, n_logs), bx)
    # D1 split inside the train log
    tr_idx, ho_idx = _split_logs(n_train, 0.2, seed)
    q_cf = fit_qhat_bank(dataset, train, bx, ba, device)
    q_score = fit_qhat_score(bx, ba, train, device)
    temp = _policy_temperature(dataset)
    banks = {"biased": (bx, ba)}
    nll_model = fit_logged_restore(
        bx, ba, train["x_idx"], train["a"], train["r"], train["pscore"],
        objective="nll", steps=max(steps, 2500), seed=seed,
        scale0=float(dataset["env"].scale), offset0=float(dataset["env"].offset),
        device=device,
    )
    banks["nll"] = nll_model.materialize(bx, ba, device)
    for name, obj, qhat in (
        ("dm", "dm", q_cf),
        ("dr", "dr", q_cf),
        ("dm_score", "dm", q_score),
        ("dr_score", "dr", q_score),
    ):
        model = fit_policy_restore(
            bx, ba, train["x_idx"], train["a"], train["r"], train["pscore"], qhat,
            objective=obj, temperature=temp, steps=steps, seed=seed, device=device,
        )
        banks[name] = model.materialize(bx, ba, device)
    o1 = oracle_restore_row(dataset, bias_label=label, seed=seed, nn_queries=nn_queries)
    from training.embedding_restore_oracle import apply_affine, fit_affine
    Au, bu = fit_affine(bx, cx)
    Aa, baa = fit_affine(ba, ca)
    banks["oracle"] = (apply_affine(bx, Au, bu), apply_affine(ba, Aa, baa))

    t_log = _policy_temperature(dataset)
    eval_temp = float(EVAL_TEMP_MULT) * float(t_log)
    true_logger_v = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], t_log)
    true_eval_v = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], eval_temp)

    rows = []
    for name, (ux, ua) in banks.items():
        m = restore_metrics(cx, ca, ux, ua, biased_x=bx, biased_a=ba, nn_queries=nn_queries, seed=seed)
        d1, d2, d2e, d3, greedy = _consumer_row(
            dataset, ope, ux, ua, train,
            train["x_idx"][ho_idx], train["a"][ho_idx], train["r"][ho_idx],
            train["x_idx"][tr_idx], train["a"][tr_idx], train["r"][tr_idx],
            device,
            true_logger_v=true_logger_v, true_eval_v=true_eval_v, eval_temp=eval_temp,
        )
        row = {
            "bias": label,
            "seed": int(seed),
            "bank": name,
            "n_train": int(n_train),
            "n_ope": int(n_ope),
            "G1": m["G1_score_corr"],
            "G1_biased": m["baseline_G1_score_corr"],
            "delta_G1": m["delta_G1_vs_biased"],
            "o1_G1": float(o1["G1_score_corr"]),
            "d1_bce": d1["holdout_bce"],
            "d1_brier": d1["holdout_brier"],
            "d2_snips": d2["snips"],
            "d2_dr": d2["dr"],
            "d2_dm": d2["dm"],
            "d2_true_logger_v": d2["true_v"],
            "d2_snips_abs_err": d2["snips_abs_err"],
            "d2_dr_abs_err": d2["dr_abs_err"],
            "d2_dm_abs_err": d2["dm_abs_err"],
            "d2_ess": d2["ess"],
            "d2e_snips": d2e["snips"],
            "d2e_dr": d2e["dr"],
            "d2e_dm": d2e["dm"],
            "d2e_true_v": d2e["true_v"],
            "d2e_snips_abs_err": d2e["snips_abs_err"],
            "d2e_dr_abs_err": d2e["dr_abs_err"],
            "d2e_dm_abs_err": d2e["dm_abs_err"],
            "d2e_ess": d2e["ess"],
            "d2e_temp": eval_temp,
            "d3_pc_dr": d3["pc_dr"],
            "d3_pc_abs_err": d3["pc_abs_err"],
            "d3_knn_overlap_clean": d3["knn_overlap_clean"],
            "greedy_on_bank": greedy,
        }
        rows.append(row)
        print(
            f"n={n_train} {label} {name}: G1 {row['G1']:.3f} (biased {row['G1_biased']:.3f}, O1 {row['o1_G1']:.3f}) "
            f"D1 {row['d1_bce']:.4f} D2 DR err {row['d2_dr_abs_err']:.4f} "
            f"D2e DR err {row['d2e_dr_abs_err']:.4f} "
            f"D3 PC err {row['d3_pc_abs_err']:.4f} kNN∩clean {row['d3_knn_overlap_clean']:.3f}",
            flush=True,
        )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["ml"])
    p.add_argument("--emb-dir", type=Path, default=Path("BPR/embeddings_mlsize"))
    p.add_argument("--seeds", nargs="+", type=int, default=[100])
    p.add_argument("--ctr", type=float, default=0.05)
    p.add_argument("--n-train", nargs="+", type=int, default=[N_TRAIN])
    p.add_argument("--n-ope", type=int, default=N_OPE)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--nn-queries", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("artifacts/full_study/misspec_experiment/embedding_restore_phase3"))
    add_world_arguments(p, bias_default=("medium/none/none", "high/none/none", "medium"))
    args = p.parse_args(argv)
    enable_determinism()
    args.out.mkdir(parents=True, exist_ok=True)
    world_opts = world_options_from_args(args)
    biases = resolve_bias_configs(args.bias_configs)
    device = _device()
    rows = []
    for ds in args.datasets:
        for seed in args.seeds:
            for bias in biases:
                seed_everything(seed)
                dataset, _, _, label = build_condition_world(
                    ds, args.emb_dir, bias, args.ctr, seed, world_options=world_opts,
                )
                for n_train in args.n_train:
                    cell = run_cell(
                        dataset, label=label, seed=seed, n_train=int(n_train), n_ope=args.n_ope,
                        steps=args.steps, nn_queries=args.nn_queries, device=device,
                    )
                    for row in cell:
                        row["dataset"] = ds
                    rows.extend(cell)
                    pd.DataFrame(rows).to_csv(args.out / "phase3_dmdr.csv", index=False)
    df = pd.DataFrame(rows)
    csv_path = args.out / "phase3_dmdr.csv"
    df.to_csv(csv_path, index=False)
    summary = df.groupby(["dataset", "n_train", "bias", "bank"], as_index=False).mean(numeric_only=True)
    summary.to_csv(args.out / "phase3_dmdr_SUMMARY.csv", index=False)
    meta = {
        "protocol": "embedding restore DM/DR + Phase 3",
        "no_negative_mining": True,
        "objectives": ["nll", "dm", "dr", "dm_score", "dr_score"],
        "qhat_train": {
            "dm/dr": "interaction logistic on biased bank",
            "dm_score/dr_score": "1-d logistic on biased logger scores",
        },
        "n_train": list(args.n_train),
        "n_ope": args.n_ope,
        "steps": args.steps,
        "datasets": args.datasets,
        "seeds": args.seeds,
        "bias_configs": list(biases),
        "residual_gamma": float(getattr(args, "residual_gamma", 0.0) or 0.0),
        "residual_kind": str(getattr(args, "residual_kind", "none") or "none"),
        "residual_spec": str(getattr(args, "residual_spec", "") or ""),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nWrote {csv_path}")
    cols = [
        "n_train", "bias", "bank", "G1", "delta_G1", "d1_bce",
        "d2_dr_abs_err", "d2e_dr_abs_err", "d3_pc_abs_err", "d3_knn_overlap_clean",
    ]
    print(summary[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
