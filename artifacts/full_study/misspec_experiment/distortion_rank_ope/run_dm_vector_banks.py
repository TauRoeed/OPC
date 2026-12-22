"""Direct method with one model and one log, changing only the vectors.

Each cell collects 100k train logs and 20k held-out logs from that world's logger.
The reward model is always the interaction logistic. The vectors given to it are:

- clean: the oracle taste factors
- biased: the distorted vectors already in the world
- random: Gaussian vectors with the clean bank's standard deviation

Two direct-method values are then formed from each fitted reward model:

- logging reward: DM of the policy that collected the logs
- fixed clean policy: DM of the clean-score eval policy at 1.5 times the
  undistorted logging temperature

Gamma is 0. Seeds 100-102. MovieLens.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from training.embedding_restore_dmdr import (
    EVAL_TEMP_MULT,
    _true_softmax_value,
    fit_qhat_bank,
    ope_fixed_policy,
)
from training.embedding_restore_oracle import taste_slice
from training.run_full_study import build_condition_world
from training.trainer_trials import _policy_temperature, _simulate_from_embedding_policy
from utils.embedding_restore_metrics import restore_metrics
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import ensure_exact_env_q_cache, get_train_data

OUT = Path(__file__).resolve().parent
EMB = Path("/home/roee/git-repos/OPC/BPR/embeddings_mlsize")
SEEDS = (100, 101, 102)
N_TRAIN = 100_000
N_OPE = 20_000
KEPT = 0.75
CELLS = (
    ("none", None, "none"),
    ("medium/none/none", None, "warp"),
    ("none/medium/none", None, "cluster"),
    ("none/none/medium", None, "vector"),
    ("medium", None, "combined"),
    ("medium/none/none", KEPT, "warp"),
    ("none/medium/none", KEPT, "cluster"),
    ("none/none/medium", KEPT, "vector"),
)


def _bce(q: np.ndarray, users, actions, rewards) -> float:
    p = np.clip(q[np.asarray(users, dtype=np.int64), np.asarray(actions, dtype=np.int64)], 1e-6, 1 - 1e-6)
    r = np.asarray(rewards, dtype=np.float64)
    return float(-np.mean(r * np.log(p) + (1.0 - r) * np.log(1.0 - p)))


def _random_bank(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scale = float(np.std(clean))
    return rng.normal(0.0, scale, size=clean.shape).astype(np.float32)


def main() -> None:
    enable_determinism()
    device = torch.device("cpu")
    rows = []
    for seed in SEEDS:
        for bias, kept, family in CELLS:
            opts = {} if kept is None else {"bias_kept_target": float(kept)}
            seed_everything(seed)
            dataset, _, _, label = build_condition_world(
                "ml", EMB, bias, 0.05, seed, world_options=opts,
            )
            ensure_exact_env_q_cache(dataset)
            cx, ca, bx, ba = taste_slice(dataset)
            geo = restore_metrics(cx, ca, bx, ba, biased_x=bx, biased_a=ba, nn_queries=256, seed=seed)
            n_logs = N_TRAIN + N_OPE
            sim = _simulate_from_embedding_policy(
                dataset, dataset["our_x"], dataset["our_a"], n_logs,
                random_state=int(derive_seed(seed, "dm_vector_banks", n_logs)),
            )
            train = get_train_data(int(dataset["n_actions"]), N_TRAIN, sim, np.arange(N_TRAIN), bx)
            ope = get_train_data(int(dataset["n_actions"]), N_OPE, sim, np.arange(N_TRAIN, n_logs), bx)

            clean_world, _, _, _ = build_condition_world("ml", EMB, "none", 0.05, seed)
            t_eval = float(EVAL_TEMP_MULT) * float(_policy_temperature(clean_world))
            t_log = float(_policy_temperature(dataset))
            true_log = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], t_log)
            true_eval = _true_softmax_value(dataset, cx, ca, t_eval)
            logged_mean = float(np.mean(ope["r"]))

            rng = np.random.default_rng(derive_seed(seed, "dm_vector_banks_random", label))
            banks = {
                "clean": (cx, ca),
                "biased": (bx, ba),
                "random": (_random_bank(cx, rng), _random_bank(ca, rng)),
            }
            truth_q = np.asarray(dataset["q_x_a"], dtype=np.float64)
            for bank_name, (ux, ua) in banks.items():
                q = fit_qhat_bank(dataset, train, ux, ua, device)
                q_np = q.detach().cpu().numpy().astype(np.float64)
                log_est = ope_fixed_policy(
                    dataset, ope, q, device,
                    ux_pol=dataset["our_x"], ua_pol=dataset["our_a"],
                    temperature=t_log, true_v=true_log,
                )
                eval_est = ope_fixed_policy(
                    dataset, ope, q, device,
                    ux_pol=cx, ua_pol=ca,
                    temperature=t_eval, true_v=true_eval,
                )
                rows.append({
                    "seed": seed,
                    "family": family,
                    "bias": label,
                    "kept_target": kept if kept is not None else np.nan,
                    "G1": float(geo["G1_score_corr"]),
                    "bank": bank_name,
                    "holdout_bce": _bce(q_np, ope["x_idx"], ope["a"], ope["r"]),
                    "catalog_mae": float(np.mean(np.abs(q_np - truth_q))),
                    "logged_mean_reward": logged_mean,
                    "true_logging_value": true_log,
                    "dm_logging": log_est["dm"],
                    "dm_logging_abs_err": log_est["dm_abs_err"],
                    "true_clean_eval_value": true_eval,
                    "dm_clean_eval": eval_est["dm"],
                    "dm_clean_eval_abs_err": eval_est["dm_abs_err"],
                    "n_train": N_TRAIN,
                    "n_ope": N_OPE,
                    "gamma": 0.0,
                })
                print(
                    f"seed {seed} {label} {bank_name}: "
                    f"DM log err {log_est['dm_abs_err']:.5f} "
                    f"DM eval err {eval_est['dm_abs_err']:.5f} "
                    f"catalog MAE {rows[-1]['catalog_mae']:.5f}",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dm_vector_banks.csv", index=False)
    summary = (
        df.groupby(["family", "kept_target", "bank"], dropna=False, as_index=False)
        .agg(
            G1=("G1", "mean"),
            holdout_bce=("holdout_bce", "mean"),
            catalog_mae=("catalog_mae", "mean"),
            dm_logging_abs_err=("dm_logging_abs_err", "mean"),
            dm_clean_eval_abs_err=("dm_clean_eval_abs_err", "mean"),
            true_logging_value=("true_logging_value", "mean"),
            dm_logging=("dm_logging", "mean"),
        )
    )
    summary.to_csv(OUT / "dm_vector_banks_SUMMARY.csv", index=False)
    (OUT / "dm_vector_banks_meta.json").write_text(json.dumps({
        "question": "With the same interaction model and the same logs, what changes when only the vectors change?",
        "banks": ["clean", "biased", "random"],
        "dm_logging": "direct-method estimate of the logging policy value",
        "dm_clean_eval": "direct-method estimate of the clean-score eval policy",
        "seeds": list(SEEDS),
        "n_train": N_TRAIN,
        "n_ope": N_OPE,
        "gamma": 0.0,
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
