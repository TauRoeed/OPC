"""Off-policy consumers under warp / group / vector, plus offline bank selection.

Questions:
  1. Does PC's item graph / PC-DR survive vector noise better than warp or group?
  2. Can D1 / D2e / D3 / offline PC value pick a restored bank that is actually better?

Worlds are matched on joint signal_kept via ``--bias-kept-target`` (default 0.75).
Banks: biased, nll, dm, oracle. No negative mining.

Usage:
  python -m training.embedding_restore_pc_probe \\
    --datasets ml --emb-dir BPR/embeddings_mlsize \\
    --out artifacts/full_study/misspec_experiment/embedding_restore_pc_probe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.custom_losses import DRPolicyLoss
from models.models import CFModel, make_policy_transform
from models.policy_convolution import item_knn, logging_neighbor_mean, pc_dr_loss
from training.embedding_restore_dmdr import (
    EVAL_TEMP_MULT,
    _true_softmax_value,
    fit_policy_restore,
    fit_qhat_bank,
    ope_fixed_policy,
)
from training.embedding_restore_logged import (
    _split_logs,
    d1_linear_q,
    fit_logged_restore,
)
from training.embedding_restore_oracle import apply_affine, fit_affine, oracle_restore_row, taste_slice
from training.run_full_study import build_condition_world
from training.trainer_trials import (
    _cf_model_inputs,
    _policy_greedy_reward_from_embeddings,
    _policy_temperature,
    _simulate_from_embedding_policy,
)
from utils.embedding_restore_metrics import pairwise_scores, restore_metrics
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import get_train_data

HARMONIC = 0.1
PC_K = 16
PC_EPOCHS = 10
PC_BATCH = 1024
PC_LR = 1e-3
N_TRAIN = 100_000
N_OPE = 20_000
RESTORE_STEPS = 1500


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _knn_overlap(ua: np.ndarray, clean_a: np.ndarray, k: int, device) -> float:
    knn = item_knn(ua, int(k), device=device)
    knn_c = item_knn(clean_a, int(k), device=device)
    return float(np.mean([
        len(set(knn[i].tolist()) & set(knn_c[i].tolist())) / float(k)
        for i in range(knn.shape[0])
    ]))


def _train_pc_on_bank(dataset, train, ux, ua, q_cf, device, seed: int, *, epochs: int):
    """Short PC-DR linear policy warm-started from this bank. Returns (greedy, softmax, offline_pc)."""
    x, a, pop = _cf_model_inputs(dataset, ux, ua)
    model = CFModel(
        int(dataset["n_users"]),
        int(dataset["n_actions"]),
        int(x.shape[1]),
        initial_user_embeddings=torch.as_tensor(np.asarray(x, dtype=np.float32)),
        initial_actions_embeddings=torch.as_tensor(np.asarray(a, dtype=np.float32)),
        user_transform=make_policy_transform("linear", int(x.shape[1])),
        action_transform=make_policy_transform("linear", int(a.shape[1])),
        temperature=_policy_temperature(dataset),
        learn_logit_scale=False,
        **pop,
    ).to(device)
    knn = item_knn(ua, PC_K, device=device)
    mu = logging_neighbor_mean(
        ux, ua, train["x_idx"], train["a"], knn, _policy_temperature(dataset), device=device,
    )
    opt = torch.optim.Adam(model.parameters(), lr=PC_LR)
    n = int(len(train["a"]))
    users = torch.as_tensor(np.asarray(train["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(train["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(train["r"], dtype=np.float32), device=device)
    mu_t = torch.as_tensor(np.asarray(mu, dtype=np.float32), device=device)
    knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_seed(seed, "pc_probe_batches"))
    model.train()
    for _ in range(int(epochs)):
        order = torch.randperm(n, generator=gen)
        for s in range(0, n, PC_BATCH):
            take = order[s:s + PC_BATCH]
            logits = model._dot_scores(users[take]) / max(float(model.temperature), 1e-8)
            loss = pc_dr_loss(
                logits, actions[take], rewards[take], q_cf[users[take]], mu_t[take], knn_t,
                harmonic_lambda=HARMONIC,
            )
            if int(take.shape[0]) != PC_BATCH:
                loss = loss * (int(take.shape[0]) / float(PC_BATCH))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    user_emb, item_emb = model.get_params()
    user_emb = user_emb.detach().cpu().numpy()
    item_emb = item_emb.detach().cpu().numpy()
    greedy = float(_policy_greedy_reward_from_embeddings(dataset, user_emb, item_emb))
    # offline PC value on the train log under the fitted policy (same formula as OPE, train rows)
    offline = _offline_pc_value(model, train, q_cf, mu, knn, device)
    return greedy, offline


def _offline_pc_value(model, rows, q_full, mu, knn, device) -> float:
    users = torch.as_tensor(np.asarray(rows["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(rows["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(rows["r"], dtype=np.float32), device=device)
    mu_t = torch.as_tensor(np.asarray(mu, dtype=np.float32), device=device)
    knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
    total = 0.0
    n = int(users.shape[0])
    model.eval()
    with torch.no_grad():
        for s in range(0, n, 1024):
            e = min(n, s + 1024)
            logits = model._dot_scores(users[s:e]) / max(float(model.temperature), 1e-8)
            total += float((-pc_dr_loss(
                logits, actions[s:e], rewards[s:e], q_full[users[s:e]], mu_t[s:e], knn_t,
                harmonic_lambda=HARMONIC,
            )) * (e - s))
    return total / max(n, 1)


def _train_dr_on_bank(dataset, train, ux, ua, q_cf, device, seed: int, *, epochs: int):
    x, a, pop = _cf_model_inputs(dataset, ux, ua)
    model = CFModel(
        int(dataset["n_users"]),
        int(dataset["n_actions"]),
        int(x.shape[1]),
        initial_user_embeddings=torch.as_tensor(np.asarray(x, dtype=np.float32)),
        initial_actions_embeddings=torch.as_tensor(np.asarray(a, dtype=np.float32)),
        user_transform=make_policy_transform("linear", int(x.shape[1])),
        action_transform=make_policy_transform("linear", int(a.shape[1])),
        temperature=_policy_temperature(dataset),
        learn_logit_scale=False,
        **pop,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=PC_LR)
    loss_fn = DRPolicyLoss(use_log_trick=False, weights=f"harmonic:{HARMONIC}")
    n = int(len(train["a"]))
    users = torch.as_tensor(np.asarray(train["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(train["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(train["r"], dtype=np.float32), device=device)
    pscore = torch.as_tensor(np.asarray(train["pscore"], dtype=np.float32), device=device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_seed(seed, "dr_probe_batches"))
    model.train()
    for _ in range(int(epochs)):
        order = torch.randperm(n, generator=gen)
        for s in range(0, n, PC_BATCH):
            take = order[s:s + PC_BATCH]
            logits = model._dot_scores(users[take]) / max(float(model.temperature), 1e-8)
            pi = torch.softmax(logits, dim=1)
            loss = loss_fn(pscore[take], q_cf[users[take]], pi, rewards[take], actions[take])
            if int(take.shape[0]) != PC_BATCH:
                loss = loss * (int(take.shape[0]) / float(PC_BATCH))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    user_emb, item_emb = model.get_params()
    return float(_policy_greedy_reward_from_embeddings(
        dataset, user_emb.detach().cpu().numpy(), item_emb.detach().cpu().numpy(),
    ))


def run_cell(dataset, *, label: str, seed: int, n_train: int, n_ope: int, steps: int, nn_queries: int, pc_epochs: int, device):
    cx, ca, bx, ba = taste_slice(dataset)
    n_logs = int(n_train) + int(n_ope)
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "pc_probe_logs", n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), n_train, sim, np.arange(n_train), bx)
    ope = get_train_data(int(dataset["n_actions"]), n_ope, sim, np.arange(n_train, n_logs), bx)
    tr_idx, ho_idx = _split_logs(n_train, 0.2, seed)
    q_biased = fit_qhat_bank(dataset, train, bx, ba, device)
    temp = _policy_temperature(dataset)
    banks = {"biased": (bx, ba)}
    nll = fit_logged_restore(
        bx, ba, train["x_idx"], train["a"], train["r"], train["pscore"],
        objective="nll", steps=max(steps, 2500), seed=seed,
        scale0=float(dataset["env"].scale), offset0=float(dataset["env"].offset), device=device,
    )
    banks["nll"] = nll.materialize(bx, ba, device)
    dm = fit_policy_restore(
        bx, ba, train["x_idx"], train["a"], train["r"], train["pscore"], q_biased,
        objective="dm", temperature=temp, steps=steps, seed=seed, device=device,
    )
    banks["dm"] = dm.materialize(bx, ba, device)
    o1 = oracle_restore_row(dataset, bias_label=label, seed=seed, nn_queries=nn_queries)
    Au, bu = fit_affine(bx, cx)
    Aa, baa = fit_affine(ba, ca)
    banks["oracle"] = (apply_affine(bx, Au, bu), apply_affine(ba, Aa, baa))

    t_log = _policy_temperature(dataset)
    eval_temp = float(EVAL_TEMP_MULT) * float(t_log)
    true_eval_v = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], eval_temp)
    logger_greedy = float(_policy_greedy_reward_from_embeddings(dataset, dataset["our_x"], dataset["our_a"]))

    rows = []
    for name, (ux, ua) in banks.items():
        m = restore_metrics(cx, ca, ux, ua, biased_x=bx, biased_a=ba, nn_queries=nn_queries, seed=seed)
        q_full = fit_qhat_bank(dataset, train, ux, ua, device)
        d1_scores = pairwise_scores(ux, ua)
        d1 = d1_linear_q(
            d1_scores[train["x_idx"][tr_idx], train["a"][tr_idx]], train["r"][tr_idx],
            d1_scores[train["x_idx"][ho_idx], train["a"][ho_idx]], train["r"][ho_idx],
        )
        d2e = ope_fixed_policy(
            dataset, ope, q_full, device,
            ux_pol=dataset["our_x"], ua_pol=dataset["our_a"],
            temperature=eval_temp, true_v=true_eval_v,
        )
        knn_ov = _knn_overlap(ua, ca, PC_K, device)
        # PC-DR of the fixed eval policy with kNN from this bank
        knn = item_knn(ua, PC_K, device=device)
        mu = logging_neighbor_mean(
            dataset["our_x"], dataset["our_a"], ope["x_idx"], ope["a"], knn, t_log, device=device,
        )
        users = torch.as_tensor(np.asarray(ope["x_idx"], dtype=np.int64), device=device)
        actions = torch.as_tensor(np.asarray(ope["a"], dtype=np.int64), device=device)
        rewards = torch.as_tensor(np.asarray(ope["r"], dtype=np.float32), device=device)
        mu_t = torch.as_tensor(np.asarray(mu, dtype=np.float32), device=device)
        knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
        ux_log = torch.as_tensor(np.asarray(dataset["our_x"], dtype=np.float32), device=device)
        ua_log = torch.as_tensor(np.asarray(dataset["our_a"], dtype=np.float32), device=device)
        total = 0.0
        n = int(users.shape[0])
        with torch.no_grad():
            for s in range(0, n, 1024):
                e = min(n, s + 1024)
                logits = (ux_log[users[s:e]] @ ua_log.T) / max(float(eval_temp), 1e-8)
                total += float((-pc_dr_loss(
                    logits, actions[s:e], rewards[s:e], q_full[users[s:e]], mu_t[s:e], knn_t,
                    harmonic_lambda=HARMONIC,
                )) * (e - s))
        pc_eval = total / max(n, 1)
        pc_greedy, pc_offline = _train_pc_on_bank(
            dataset, train, ux, ua, q_full, device, seed, epochs=pc_epochs,
        )
        dr_greedy = _train_dr_on_bank(
            dataset, train, ux, ua, q_full, device, seed, epochs=pc_epochs,
        )
        bank_greedy = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
        row = {
            "bias": label,
            "seed": int(seed),
            "bank": name,
            "n_train": int(n_train),
            "G1": m["G1_score_corr"],
            "G1_biased": m["baseline_G1_score_corr"],
            "o1_G1": float(o1["G1_score_corr"]),
            "d1_bce": d1["holdout_bce"],
            "d2e_dr_abs_err": d2e["dr_abs_err"],
            "d3_pc_eval_abs_err": abs(pc_eval - true_eval_v),
            "knn_overlap_clean": knn_ov,
            "bank_greedy": bank_greedy,
            "logger_greedy": logger_greedy,
            "pc_greedy": pc_greedy,
            "pc_offline": pc_offline,
            "dr_greedy": dr_greedy,
            "pc_minus_dr": pc_greedy - dr_greedy,
            "pc_minus_logger": pc_greedy - logger_greedy,
        }
        rows.append(row)
        print(
            f"{label} {name}: G1 {row['G1']:.3f} kNN∩ {row['knn_overlap_clean']:.3f} "
            f"D2e {row['d2e_dr_abs_err']:.4f} D3 {row['d3_pc_eval_abs_err']:.4f} "
            f"PC greedy {row['pc_greedy']:.4f} (DR {row['dr_greedy']:.4f}, "
            f"ΔPC-DR {row['pc_minus_dr']:+.4f}) offlinePC {row['pc_offline']:.4f}",
            flush=True,
        )
    return rows


def _selection_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per bias: which bank each offline rule picks, and how that compares to oracle truths."""
    out = []
    for bias, g in df.groupby("bias"):
        best_g1 = g.loc[g["G1"].idxmax(), "bank"]
        best_pc = g.loc[g["pc_greedy"].idxmax(), "bank"]
        rules = {
            "min_d1_bce": g.loc[g["d1_bce"].idxmin(), "bank"],
            "min_d2e_err": g.loc[g["d2e_dr_abs_err"].idxmin(), "bank"],
            "min_d3_err": g.loc[g["d3_pc_eval_abs_err"].idxmin(), "bank"],
            "max_knn": g.loc[g["knn_overlap_clean"].idxmax(), "bank"],
            "max_pc_offline": g.loc[g["pc_offline"].idxmax(), "bank"],
            "max_bank_greedy": g.loc[g["bank_greedy"].idxmax(), "bank"],
        }
        for rule, pick in rules.items():
            row = g[g["bank"] == pick].iloc[0]
            out.append({
                "bias": bias,
                "rule": rule,
                "picked": pick,
                "best_G1_bank": best_g1,
                "best_pc_greedy_bank": best_pc,
                "picked_G1": float(row["G1"]),
                "picked_pc_greedy": float(row["pc_greedy"]),
                "hit_best_G1": pick == best_g1,
                "hit_best_pc": pick == best_pc,
                "gap_G1_to_best": float(g["G1"].max() - row["G1"]),
                "gap_pc_to_best": float(g["pc_greedy"].max() - row["pc_greedy"]),
            })
    return pd.DataFrame(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["ml"])
    p.add_argument("--emb-dir", type=Path, default=Path("BPR/embeddings_mlsize"))
    p.add_argument("--seeds", nargs="+", type=int, default=[100])
    p.add_argument("--ctr", type=float, default=0.05)
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--n-ope", type=int, default=N_OPE)
    p.add_argument("--steps", type=int, default=RESTORE_STEPS)
    p.add_argument("--nn-queries", type=int, default=256)
    p.add_argument("--pc-epochs", type=int, default=PC_EPOCHS)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/full_study/misspec_experiment/embedding_restore_pc_probe"),
    )
    add_world_arguments(
        p,
        bias_default=("medium/none/none", "none/medium/none", "none/none/medium"),
    )
    args = p.parse_args(argv)
    enable_determinism()
    args.out.mkdir(parents=True, exist_ok=True)
    world_opts = world_options_from_args(args)
    # matched severity unless the caller already set one
    if world_opts.get("bias_kept_target") is None:
        world_opts["bias_kept_target"] = 0.75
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
                kept = float(dataset.get("world", {}).get("signal_kept", float("nan")))
                print(f"\n=== {ds} seed {seed} {label} signal_kept={kept:.3f} ===", flush=True)
                cell = run_cell(
                    dataset, label=label, seed=seed, n_train=args.n_train, n_ope=args.n_ope,
                    steps=args.steps, nn_queries=args.nn_queries, pc_epochs=args.pc_epochs,
                    device=device,
                )
                for row in cell:
                    row["dataset"] = ds
                    row["signal_kept"] = kept
                rows.extend(cell)
                pd.DataFrame(rows).to_csv(args.out / "pc_probe.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "pc_probe.csv", index=False)
    sel = _selection_table(df)
    sel.to_csv(args.out / "pc_probe_selection.csv", index=False)
    meta = {
        "protocol": "PC/OPE resilience + offline bank selection",
        "bias_kept_target": world_opts.get("bias_kept_target"),
        "n_train": args.n_train,
        "n_ope": args.n_ope,
        "pc_epochs": int(args.pc_epochs),
        "pc_k": PC_K,
        "banks": ["biased", "nll", "dm", "oracle"],
        "bias_configs": list(biases),
        "seeds": args.seeds,
        "datasets": args.datasets,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    cols = [
        "bias", "bank", "signal_kept", "G1", "knn_overlap_clean",
        "d2e_dr_abs_err", "d3_pc_eval_abs_err", "pc_greedy", "dr_greedy", "pc_minus_dr", "pc_offline",
    ]
    print("\n=== banks ===")
    print(df[cols].to_string(index=False))
    print("\n=== selection ===")
    print(sel.to_string(index=False))
    print(f"\nWrote {args.out / 'pc_probe.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
