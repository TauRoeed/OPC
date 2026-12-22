"""Logged-action PC neighborhoods: biased graph vs clean (GT) graph.

For each holdout logged action a, build kNN from biased item factors and from
clean item factors. Report how close those neighborhoods sit to the true
embedding a* of that same action, and how the convolution mass μ̄ differs.

This is not catalog-wide neighbor-ID overlap (the earlier knn∩clean number).

Usage:
  python -m training.embedding_restore_pc_gt_knn \\
    --datasets ml --emb-dir BPR/embeddings_mlsize \\
    --bias-configs medium/none/none none/medium/none none/none/medium \\
    --bias-kept-target 0.75 \\
    --out artifacts/full_study/misspec_experiment/embedding_restore_pc_gt_knn
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.policy_convolution import item_knn, logging_neighbor_mean
from training.embedding_restore_oracle import taste_slice
from training.run_full_study import build_condition_world
from training.trainer_trials import _policy_temperature, _simulate_from_embedding_policy
from utils.embedding_restore_metrics import restore_metrics
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import get_train_data

PC_K = 16
N_TRAIN = 100_000
N_OPE = 20_000


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def neighborhood_distance_to_action(
    knn: np.ndarray,
    actions: np.ndarray,
    clean_a: np.ndarray,
    *,
    exclude_self: bool = True,
) -> dict[str, float]:
    """Mean distance of knn(a) neighbors to clean a*, over logged actions.

    Distances are computed in the clean embedding space (the GT of the played action).
    Column 0 of ``item_knn`` is the item itself; by default it is dropped so the
    metric is about the other neighbors used in the convolution average.
    """
    actions = np.asarray(actions, dtype=np.int64)
    clean = np.asarray(clean_a, dtype=np.float64)
    clean_n = _l2_normalize(clean)
    start = 1 if exclude_self else 0
    neigh = knn[actions][:, start:]  # [n_logs, k'] 
    # clean vectors of neighbors and of the logged action
    a_star = clean[actions]  # [n, d]
    a_star_n = clean_n[actions]
    # gather neighbor embeddings: [n, k', d]
    nb = clean[neigh]
    nb_n = clean_n[neigh]
    # euclidean to a*
    diff = nb - a_star[:, None, :]
    euc = np.sqrt(np.maximum((diff * diff).sum(axis=-1), 0.0))  # [n, k']
    # cosine distance = 1 - cos
    cos = (nb_n * a_star_n[:, None, :]).sum(axis=-1)
    cos_dist = 1.0 - cos
    # also distance of the neighborhood *mean* embedding to a*
    mean_nb = nb.mean(axis=1)
    mean_euc = np.linalg.norm(mean_nb - a_star, axis=1)
    mean_nb_n = _l2_normalize(mean_nb)
    mean_cos_dist = 1.0 - (mean_nb_n * a_star_n).sum(axis=1)
    return {
        "mean_neighbor_l2_to_a_star": float(euc.mean()),
        "mean_neighbor_cosdist_to_a_star": float(cos_dist.mean()),
        "mean_nbhd_mean_l2_to_a_star": float(mean_euc.mean()),
        "mean_nbhd_mean_cosdist_to_a_star": float(mean_cos_dist.mean()),
        "median_neighbor_l2_to_a_star": float(np.median(euc)),
        "median_neighbor_cosdist_to_a_star": float(np.median(cos_dist)),
    }


def logged_neighbor_id_overlap(knn_a: np.ndarray, knn_b: np.ndarray, actions: np.ndarray) -> float:
    """Mean set overlap of the two graphs at logged actions only (incl. self column)."""
    actions = np.asarray(actions, dtype=np.int64)
    k = knn_a.shape[1]
    return float(np.mean([
        len(set(knn_a[a].tolist()) & set(knn_b[a].tolist())) / float(k)
        for a in actions
    ]))


def pi0_at_logged(ux, ua, users, actions, temperature: float) -> np.ndarray:
    users = np.asarray(users, dtype=np.int64)
    actions = np.asarray(actions, dtype=np.int64)
    ux = np.asarray(ux, dtype=np.float64)
    ua = np.asarray(ua, dtype=np.float64)
    t = max(float(temperature), 1e-8)
    out = np.empty(len(users), dtype=np.float64)
    for s in range(0, len(users), 2048):
        e = min(len(users), s + 2048)
        logits = (ux[users[s:e]] @ ua.T) / t
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        out[s:e] = p[np.arange(e - s), actions[s:e]]
    return out


def run_cell(dataset, *, label: str, seed: int, n_train: int, n_ope: int, k: int, device):
    cx, ca, bx, ba = taste_slice(dataset)
    # logger factors may include a popularity column; taste_slice drops it for geometry.
    # PC graphs and distances use taste factors; μ̄ uses the actual logger scores.
    n_logs = int(n_train) + int(n_ope)
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "pc_gt_knn_logs", n_logs)),
    )
    ope = get_train_data(
        int(dataset["n_actions"]), n_ope, sim, np.arange(n_train, n_logs), bx,
    )
    users = np.asarray(ope["x_idx"], dtype=np.int64)
    actions = np.asarray(ope["a"], dtype=np.int64)
    t_log = _policy_temperature(dataset)

    knn_biased = item_knn(ba, int(k), device=device)
    knn_clean = item_knn(ca, int(k), device=device)

    dist_biased = neighborhood_distance_to_action(knn_biased, actions, ca, exclude_self=True)
    dist_clean = neighborhood_distance_to_action(knn_clean, actions, ca, exclude_self=True)
    # including self: clean graph mean neighbor distance shrinks a lot (self has dist 0)
    dist_biased_incl = neighborhood_distance_to_action(knn_biased, actions, ca, exclude_self=False)
    dist_clean_incl = neighborhood_distance_to_action(knn_clean, actions, ca, exclude_self=False)

    overlap_logged = logged_neighbor_id_overlap(knn_biased, knn_clean, actions)
    overlap_catalog = float(np.mean([
        len(set(knn_biased[i].tolist()) & set(knn_clean[i].tolist())) / float(k)
        for i in range(knn_biased.shape[0])
    ]))

    # μ̄ under logger π0, convolved with each graph
    mu_biased = logging_neighbor_mean(
        dataset["our_x"], dataset["our_a"], users, actions, knn_biased, t_log, device=device,
    )
    mu_clean = logging_neighbor_mean(
        dataset["our_x"], dataset["our_a"], users, actions, knn_clean, t_log, device=device,
    )
    p0 = pi0_at_logged(dataset["our_x"], dataset["our_a"], users, actions, t_log)

    row = {
        "bias": label,
        "seed": int(seed),
        "k": int(k),
        "n_ope": int(n_ope),
        "signal_kept": float(dataset.get("world", {}).get("signal_kept", float("nan"))),
        "G1_biased": float(restore_metrics(
            cx, ca, bx, ba, biased_x=bx, biased_a=ba, nn_queries=64, seed=seed,
        )["G1_score_corr"]),
        "knn_id_overlap_logged": overlap_logged,
        "knn_id_overlap_catalog": overlap_catalog,
        # exclude self — the other k-1 neighbors
        "biased_mean_l2_to_a_star": dist_biased["mean_neighbor_l2_to_a_star"],
        "clean_mean_l2_to_a_star": dist_clean["mean_neighbor_l2_to_a_star"],
        "biased_mean_cosdist_to_a_star": dist_biased["mean_neighbor_cosdist_to_a_star"],
        "clean_mean_cosdist_to_a_star": dist_clean["mean_neighbor_cosdist_to_a_star"],
        "biased_nbhd_mean_l2_to_a_star": dist_biased["mean_nbhd_mean_l2_to_a_star"],
        "clean_nbhd_mean_l2_to_a_star": dist_clean["mean_nbhd_mean_l2_to_a_star"],
        "l2_gap_biased_minus_clean": (
            dist_biased["mean_neighbor_l2_to_a_star"] - dist_clean["mean_neighbor_l2_to_a_star"]
        ),
        "cosdist_gap_biased_minus_clean": (
            dist_biased["mean_neighbor_cosdist_to_a_star"]
            - dist_clean["mean_neighbor_cosdist_to_a_star"]
        ),
        # include self (matches full PC neighborhood of size k)
        "biased_mean_l2_to_a_star_incl_self": dist_biased_incl["mean_neighbor_l2_to_a_star"],
        "clean_mean_l2_to_a_star_incl_self": dist_clean_incl["mean_neighbor_l2_to_a_star"],
        # convolution mass
        "mu_biased_mean": float(np.mean(mu_biased)),
        "mu_clean_mean": float(np.mean(mu_clean)),
        "mu_abs_diff_mean": float(np.mean(np.abs(mu_biased - mu_clean))),
        "mu_corr": float(np.corrcoef(mu_biased, mu_clean)[0, 1]),
        "mu_biased_mae_to_p0": float(np.mean(np.abs(mu_biased - p0))),
        "mu_clean_mae_to_p0": float(np.mean(np.abs(mu_clean - p0))),
        "p0_mean": float(np.mean(p0)),
    }
    print(
        f"{label}: kept={row['signal_kept']:.3f} G1={row['G1_biased']:.3f} "
        f"ID∩logged={row['knn_id_overlap_logged']:.3f} | "
        f"L2→a* biased={row['biased_mean_l2_to_a_star']:.4f} "
        f"clean={row['clean_mean_l2_to_a_star']:.4f} "
        f"gap={row['l2_gap_biased_minus_clean']:+.4f} | "
        f"cos→a* biased={row['biased_mean_cosdist_to_a_star']:.4f} "
        f"clean={row['clean_mean_cosdist_to_a_star']:.4f} | "
        f"μ̄ |bias−clean|={row['mu_abs_diff_mean']:.4g} "
        f"corr={row['mu_corr']:.3f} "
        f"MAE(μ̄,π0) bias={row['mu_biased_mae_to_p0']:.4g} clean={row['mu_clean_mae_to_p0']:.4g}",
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
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/full_study/misspec_experiment/embedding_restore_pc_gt_knn"),
    )
    add_world_arguments(
        p,
        bias_default=("medium/none/none", "none/medium/none", "none/none/medium"),
    )
    args = p.parse_args(argv)
    enable_determinism()
    args.out.mkdir(parents=True, exist_ok=True)
    world_opts = world_options_from_args(args)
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
                row = run_cell(
                    dataset, label=label, seed=seed, n_train=args.n_train, n_ope=args.n_ope,
                    k=args.k, device=device,
                )
                row["dataset"] = ds
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.out / "pc_gt_knn.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "pc_gt_knn.csv", index=False)
    (args.out / "meta.json").write_text(json.dumps({
        "metric": "logged-action neighborhood distance to clean a* + μ̄ biased vs clean graph",
        "k": args.k,
        "n_ope": args.n_ope,
        "bias_kept_target": world_opts.get("bias_kept_target"),
        "bias_configs": list(biases),
        "seeds": args.seeds,
        "datasets": args.datasets,
        "distance_space": "clean item embeddings",
        "exclude_self_in_primary_distance": True,
    }, indent=2) + "\n")
    cols = [
        "bias", "signal_kept", "G1_biased",
        "biased_mean_l2_to_a_star", "clean_mean_l2_to_a_star", "l2_gap_biased_minus_clean",
        "biased_mean_cosdist_to_a_star", "clean_mean_cosdist_to_a_star",
        "mu_abs_diff_mean", "mu_corr", "mu_biased_mae_to_p0", "mu_clean_mae_to_p0",
        "knn_id_overlap_logged",
    ]
    print("\n" + df[cols].to_string(index=False))
    print(f"\nWrote {args.out / 'pc_gt_knn.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
