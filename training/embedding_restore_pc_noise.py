"""Vector-noise ladder: convolution OPE error at none / low / medium / high.

Frozen logger and a smoother eval policy (1.5 T_log). qhat is the interaction
model on the biased bank. PC graphs: biased item kNN vs clean item kNN.
Default levels are the project's vector-only calibration. Optional
``--bias-kept-target`` cells match a chosen signal-kept severity.

Usage:
  python -m training.embedding_restore_pc_noise \\
    --datasets ml --emb-dir BPR/embeddings_mlsize \\
    --out artifacts/full_study/misspec_experiment/embedding_restore_pc_noise
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.policy_convolution import item_knn, logging_neighbor_mean, pc_dr_loss, shuffled_item_knn
from training.embedding_restore_dmdr import (
    EVAL_TEMP_MULT,
    _true_softmax_value,
    fit_qhat_bank,
    ope_fixed_policy,
)
from training.embedding_restore_oracle import taste_slice
from training.embedding_restore_pc_gt_knn import (
    logged_neighbor_id_overlap,
    neighborhood_distance_to_action,
)
from training.run_full_study import build_condition_world
from training.trainer_trials import _policy_temperature, _simulate_from_embedding_policy
from utils.embedding_restore_metrics import restore_metrics
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import get_train_data

HARMONIC = 0.1
PC_K = 16
N_TRAIN = 100_000
N_OPE = 20_000


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def random_item_knn(n_items: int, k: int, seed: int) -> np.ndarray:
    """Self plus k-1 uniformly random other items. Same degree as ``item_knn``."""
    n = int(n_items)
    k = int(k)
    rng = np.random.default_rng(int(seed))
    out = np.empty((n, k), dtype=np.int64)
    out[:, 0] = np.arange(n, dtype=np.int64)
    if k == 1:
        return out
    # Without replacement, excluding the item itself.
    for i in range(n):
        pool = np.delete(np.arange(n, dtype=np.int64), i)
        out[i, 1:] = rng.choice(pool, size=k - 1, replace=False)
    return out


def _pc_dr_value(
    ope, q_full, ux_pol, ua_pol, ux_log, ua_log, knn, t_pol, t_log, device,
) -> float:
    mu = logging_neighbor_mean(
        ux_log, ua_log, ope["x_idx"], ope["a"], knn, t_log, device=device,
    )
    users = torch.as_tensor(np.asarray(ope["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(ope["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(ope["r"], dtype=np.float32), device=device)
    mu_t = torch.as_tensor(np.asarray(mu, dtype=np.float32), device=device)
    knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
    ux_t = torch.as_tensor(np.asarray(ux_pol, dtype=np.float32), device=device)
    ua_t = torch.as_tensor(np.asarray(ua_pol, dtype=np.float32), device=device)
    total = 0.0
    n = int(users.shape[0])
    with torch.no_grad():
        for s in range(0, n, 1024):
            e = min(n, s + 1024)
            logits = (ux_t[users[s:e]] @ ua_t.T) / max(float(t_pol), 1e-8)
            total += float((-pc_dr_loss(
                logits, actions[s:e], rewards[s:e], q_full[users[s:e]], mu_t[s:e], knn_t,
                harmonic_lambda=HARMONIC,
            )) * (e - s))
    return total / max(n, 1)


def run_cell(dataset, *, label: str, seed: int, n_train: int, n_ope: int, k: int, device):
    cx, ca, bx, ba = taste_slice(dataset)
    n_logs = int(n_train) + int(n_ope)
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "pc_noise_logs", n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), n_train, sim, np.arange(n_train), bx)
    ope = get_train_data(int(dataset["n_actions"]), n_ope, sim, np.arange(n_train, n_logs), bx)
    t_log = _policy_temperature(dataset)
    eval_temp = float(EVAL_TEMP_MULT) * float(t_log)
    true_logger_v = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], t_log)
    true_eval_v = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], eval_temp)
    q_biased = fit_qhat_bank(dataset, train, bx, ba, device)
    q_clean = fit_qhat_bank(dataset, train, cx, ca, device)
    g1 = restore_metrics(cx, ca, bx, ba, biased_x=bx, biased_a=ba, nn_queries=64, seed=seed)
    knn_b = item_knn(ba, int(k), device=device)
    knn_c = item_knn(ca, int(k), device=device)
    knn_1 = item_knn(ba, 1, device=device)
    knn_rand = random_item_knn(int(ba.shape[0]), int(k), derive_seed(seed, "pc_random_items", label))
    knn_shuf = shuffled_item_knn(ba, int(k), derive_seed(seed, "pc_shuffle_items", label), device=device)
    actions = np.asarray(ope["a"], dtype=np.int64)
    dist_b = neighborhood_distance_to_action(knn_b, actions, ca, exclude_self=True)
    dist_c = neighborhood_distance_to_action(knn_c, actions, ca, exclude_self=True)
    dist_r = neighborhood_distance_to_action(knn_rand, actions, ca, exclude_self=True)
    overlap = logged_neighbor_id_overlap(knn_b, knn_c, actions)
    kept = float(dataset.get("world", {}).get("signal_kept", float("nan")))
    rows = []
    for policy, t_pol, true_v in (
        ("logger", t_log, true_logger_v),
        ("eval_1.5T", eval_temp, true_eval_v),
    ):
        d_b = ope_fixed_policy(
            dataset, ope, q_biased, device,
            ux_pol=dataset["our_x"], ua_pol=dataset["our_a"],
            temperature=t_pol, true_v=true_v,
        )
        d_c = ope_fixed_policy(
            dataset, ope, q_clean, device,
            ux_pol=dataset["our_x"], ua_pol=dataset["our_a"],
            temperature=t_pol, true_v=true_v,
        )
        pc_k1 = _pc_dr_value(
            ope, q_biased, dataset["our_x"], dataset["our_a"],
            dataset["our_x"], dataset["our_a"], knn_1, t_pol, t_log, device,
        )
        pc_b = _pc_dr_value(
            ope, q_biased, dataset["our_x"], dataset["our_a"],
            dataset["our_x"], dataset["our_a"], knn_b, t_pol, t_log, device,
        )
        pc_c = _pc_dr_value(
            ope, q_biased, dataset["our_x"], dataset["our_a"],
            dataset["our_x"], dataset["our_a"], knn_c, t_pol, t_log, device,
        )
        pc_c_q = _pc_dr_value(
            ope, q_clean, dataset["our_x"], dataset["our_a"],
            dataset["our_x"], dataset["our_a"], knn_c, t_pol, t_log, device,
        )
        pc_r = _pc_dr_value(
            ope, q_biased, dataset["our_x"], dataset["our_a"],
            dataset["our_x"], dataset["our_a"], knn_rand, t_pol, t_log, device,
        )
        pc_s = _pc_dr_value(
            ope, q_biased, dataset["our_x"], dataset["our_a"],
            dataset["our_x"], dataset["our_a"], knn_shuf, t_pol, t_log, device,
        )
        row = {
            "bias": label,
            "seed": int(seed),
            "policy": policy,
            "n_train": int(n_train),
            "n_ope": int(n_ope),
            "k": int(k),
            "signal_kept": kept,
            "G1_biased": float(g1["G1_score_corr"]),
            "knn_id_overlap_logged": overlap,
            "l2_gap_biased_minus_clean": (
                dist_b["mean_neighbor_l2_to_a_star"] - dist_c["mean_neighbor_l2_to_a_star"]
            ),
            "random_mean_l2_to_a_star": dist_r["mean_neighbor_l2_to_a_star"],
            "knn_mean_l2_to_a_star": dist_b["mean_neighbor_l2_to_a_star"],
            "clean_mean_l2_to_a_star": dist_c["mean_neighbor_l2_to_a_star"],
            "true_v": float(true_v),
            "snips_abs_err": d_b["snips_abs_err"],
            "dr_abs_err": d_b["dr_abs_err"],
            "dm_abs_err": d_b["dm_abs_err"],
            "ess": d_b["ess"],
            "pc_k1_abs_err": abs(pc_k1 - true_v),
            "pc_biased_graph_abs_err": abs(pc_b - true_v),
            "pc_clean_graph_abs_err": abs(pc_c - true_v),
            "pc_random_abs_err": abs(pc_r - true_v),
            "pc_shuffle_abs_err": abs(pc_s - true_v),
            "dr_clean_q_abs_err": d_c["dr_abs_err"],
            "pc_clean_graph_clean_q_abs_err": abs(pc_c_q - true_v),
            "snips": d_b["snips"],
            "dr": d_b["dr"],
            "pc_biased": pc_b,
            "pc_clean": pc_c,
            "pc_random": pc_r,
            "pc_shuffle": pc_s,
        }
        rows.append(row)
        print(
            f"{label} {policy}: kept={kept:.3f} G1={row['G1_biased']:.3f} "
            f"kNN∩={overlap:.3f} L2gap={row['l2_gap_biased_minus_clean']:+.3f} "
            f"DR={row['dr_abs_err']:.5f} PCbias={row['pc_biased_graph_abs_err']:.5f} "
            f"PCclean={row['pc_clean_graph_abs_err']:.5f} "
            f"PCrand={row['pc_random_abs_err']:.5f} "
            f"PCshuf={row['pc_shuffle_abs_err']:.5f}",
            flush=True,
        )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["ml"])
    p.add_argument("--emb-dir", type=Path, default=Path("BPR/embeddings_mlsize"))
    p.add_argument("--seeds", nargs="+", type=int, default=[100])
    p.add_argument("--ctr", type=float, default=0.05)
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--n-ope", type=int, default=N_OPE)
    p.add_argument("--k", type=int, default=PC_K)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/full_study/misspec_experiment/embedding_restore_pc_noise"),
    )
    add_world_arguments(
        p,
        bias_default=("none/none/none", "none/none/low", "none/none/medium", "none/none/high"),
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
                cell = run_cell(
                    dataset, label=label, seed=seed, n_train=args.n_train, n_ope=args.n_ope,
                    k=args.k, device=device,
                )
                for row in cell:
                    row["dataset"] = ds
                    row["bias_kept_target"] = world_opts.get("bias_kept_target")
                rows.extend(cell)
                pd.DataFrame(rows).to_csv(args.out / "pc_noise.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "pc_noise.csv", index=False)
    (args.out / "meta.json").write_text(json.dumps({
        "metric": "vector-noise PC OPE |error| vs DR, biased graph vs clean graph",
        "k": args.k,
        "n_train": args.n_train,
        "n_ope": args.n_ope,
        "bias_kept_target": world_opts.get("bias_kept_target"),
        "bias_configs": list(biases),
        "seeds": args.seeds,
        "datasets": args.datasets,
        "policies": ["logger", "eval_1.5T"],
        "qhat": "interaction logistic on biased bank; clean-q diagnostic also recorded",
        "residual_gamma": float(getattr(args, "residual_gamma", 0.0) or 0.0),
    }, indent=2) + "\n")
    print("\n" + df[[
        "bias", "policy", "signal_kept", "G1_biased", "knn_id_overlap_logged",
        "dr_abs_err", "pc_biased_graph_abs_err", "pc_clean_graph_abs_err",
        "pc_random_abs_err", "pc_shuffle_abs_err",
        "dr_clean_q_abs_err", "pc_clean_graph_clean_q_abs_err",
    ]].to_string(index=False))
    print(f"\nWrote {args.out / 'pc_noise.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
