"""PC learning with embedding kNN vs uniform random item neighborhoods.

Biased bank only. DR, PC on the biased kNN graph, and PC on random items.
Greedy true value is the learning metric.

Usage:
  python -m training.embedding_restore_pc_random \\
    --datasets ml --emb-dir BPR/embeddings_mlsize \\
    --out artifacts/full_study/misspec_experiment/embedding_restore_pc_random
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
from training.embedding_restore_dmdr import fit_qhat_bank
from training.embedding_restore_oracle import taste_slice
from training.embedding_restore_pc_noise import random_item_knn
from training.run_full_study import build_condition_world
from training.trainer_trials import (
    _cf_model_inputs,
    _policy_greedy_reward_from_embeddings,
    _policy_temperature,
    _simulate_from_embedding_policy,
)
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


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _new_model(dataset, ux, ua, device):
    x, a, pop = _cf_model_inputs(dataset, ux, ua)
    return CFModel(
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


def _train_pc(dataset, train, ux, ua, q_cf, knn, device, seed: int, *, epochs: int, tag: str):
    model = _new_model(dataset, ux, ua, device)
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
    gen.manual_seed(derive_seed(seed, "pc_random_batches", tag))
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
    return float(_policy_greedy_reward_from_embeddings(
        dataset, user_emb.detach().cpu().numpy(), item_emb.detach().cpu().numpy(),
    ))


def _train_dr(dataset, train, ux, ua, q_cf, device, seed: int, *, epochs: int):
    model = _new_model(dataset, ux, ua, device)
    opt = torch.optim.Adam(model.parameters(), lr=PC_LR)
    loss_fn = DRPolicyLoss(use_log_trick=False, weights=f"harmonic:{HARMONIC}")
    n = int(len(train["a"]))
    users = torch.as_tensor(np.asarray(train["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(train["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(train["r"], dtype=np.float32), device=device)
    pscore = torch.as_tensor(np.asarray(train["pscore"], dtype=np.float32), device=device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_seed(seed, "pc_random_dr_batches"))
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


def run_cell(dataset, *, label: str, seed: int, n_train: int, n_ope: int, k: int, epochs: int, device):
    _, _, bx, ba = taste_slice(dataset)
    n_logs = int(n_train) + int(n_ope)
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "pc_noise_logs", n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), n_train, sim, np.arange(n_train), bx)
    q_cf = fit_qhat_bank(dataset, train, bx, ba, device)
    knn = item_knn(ba, int(k), device=device)
    knn_rand = random_item_knn(int(ba.shape[0]), int(k), derive_seed(seed, "pc_random_items", label))
    logger_greedy = float(_policy_greedy_reward_from_embeddings(dataset, dataset["our_x"], dataset["our_a"]))
    bank_greedy = float(_policy_greedy_reward_from_embeddings(dataset, bx, ba))
    dr_g = _train_dr(dataset, train, bx, ba, q_cf, device, seed, epochs=epochs)
    pc_g = _train_pc(dataset, train, bx, ba, q_cf, knn, device, seed, epochs=epochs, tag="knn")
    rand_g = _train_pc(dataset, train, bx, ba, q_cf, knn_rand, device, seed, epochs=epochs, tag="random")
    kept = float(dataset.get("world", {}).get("signal_kept", float("nan")))
    row = {
        "bias": label,
        "seed": int(seed),
        "n_train": int(n_train),
        "k": int(k),
        "epochs": int(epochs),
        "signal_kept": kept,
        "logger_greedy": logger_greedy,
        "bank_greedy": bank_greedy,
        "dr_greedy": dr_g,
        "pc_knn_greedy": pc_g,
        "pc_random_greedy": rand_g,
        "pc_knn_minus_dr": pc_g - dr_g,
        "pc_random_minus_dr": rand_g - dr_g,
        "pc_knn_minus_random": pc_g - rand_g,
    }
    print(
        f"{label}: kept={kept:.3f} logger={logger_greedy:.4f} DR={dr_g:.4f} "
        f"PCknn={pc_g:.4f} PCrand={rand_g:.4f} "
        f"knn-rand={row['pc_knn_minus_random']:+.4f}",
        flush=True,
    )
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["ml"])
    p.add_argument("--emb-dir", type=Path, default=Path("BPR/embeddings_mlsize"))
    p.add_argument("--seeds", nargs="+", type=int, default=[100])
    p.add_argument("--ctr", type=float, default=0.05)
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--n-ope", type=int, default=N_OPE)
    p.add_argument("--k", type=int, default=PC_K)
    p.add_argument("--pc-epochs", type=int, default=PC_EPOCHS)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/full_study/misspec_experiment/embedding_restore_pc_random"),
    )
    add_world_arguments(
        p,
        bias_default=("none/none/none", "none/none/medium", "none/none/high"),
    )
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
                kept = float(dataset.get("world", {}).get("signal_kept", float("nan")))
                print(f"\n=== {ds} seed {seed} {label} signal_kept={kept:.3f} ===", flush=True)
                row = run_cell(
                    dataset, label=label, seed=seed, n_train=args.n_train, n_ope=args.n_ope,
                    k=args.k, epochs=args.pc_epochs, device=device,
                )
                row["dataset"] = ds
                row["bias_kept_target"] = world_opts.get("bias_kept_target")
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.out / "pc_random_learn.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "pc_random_learn.csv", index=False)
    (args.out / "meta.json").write_text(json.dumps({
        "metric": "greedy V: DR vs PC kNN vs PC random items",
        "k": args.k,
        "epochs": args.pc_epochs,
        "n_train": args.n_train,
        "bias_configs": list(biases),
        "seeds": args.seeds,
        "bias_kept_target": world_opts.get("bias_kept_target"),
    }, indent=2) + "\n")
    print("\n" + df.to_string(index=False))
    print(f"\nWrote {args.out / 'pc_random_learn.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
