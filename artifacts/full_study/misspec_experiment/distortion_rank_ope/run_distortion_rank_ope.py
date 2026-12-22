"""Which latent distortions move ranking and off-policy evaluation.

Each cell turns on one distortion, or the combined medium world, and leaves the
click model linear (gamma = 0). Two severities:

- named medium, the study's usual solo level
- signal kept matched at 0.75, so warp, cluster, and vector are equally severe

Ranking is the greedy click-through of the distorted scores, against the clean scores.
OPE is measured twice on a 20k held-out log, with the reward model fit on 100k train logs:

- the eval policy built from the distorted scores, at 1.5 times the logger temperature
- a fixed eval policy built from the clean scores, logged by the distorted logger

The fixed-policy row asks whether the distortion hurts evaluation after the target
policy is held still.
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
from training.trainer_trials import (
    _policy_greedy_reward_from_embeddings,
    _policy_temperature,
    _simulate_from_embedding_policy,
)
from utils.embedding_restore_metrics import restore_metrics
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import get_train_data

OUT = Path(__file__).resolve().parent
EMB = Path("/home/roee/git-repos/OPC/BPR/embeddings_mlsize")
SEEDS = (100, 101, 102)
N_TRAIN = 100_000
N_OPE = 20_000
KEPT = 0.75

# (bias spec, kept target or None, family label)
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


def _ope(dataset, rows, q, ux, ua, temperature, true_v, device) -> dict:
    return ope_fixed_policy(
        dataset, rows, q, device,
        ux_pol=ux, ua_pol=ua, temperature=temperature, true_v=true_v,
    )


def run_cell(bias: str, kept: float | None, family: str, seed: int, device: torch.device) -> dict:
    opts = {} if kept is None else {"bias_kept_target": float(kept)}
    seed_everything(seed)
    dataset, _, _, label = build_condition_world(
        "ml", EMB, bias, 0.05, seed, world_options=opts,
    )
    cx, ca, bx, ba = taste_slice(dataset)
    n_logs = N_TRAIN + N_OPE
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], n_logs,
        random_state=int(derive_seed(seed, "distortion_rank_ope", n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), N_TRAIN, sim, np.arange(N_TRAIN), bx)
    ope = get_train_data(int(dataset["n_actions"]), N_OPE, sim, np.arange(N_TRAIN, n_logs), bx)
    t_log = float(_policy_temperature(dataset))
    t_eval = float(EVAL_TEMP_MULT) * t_log
    q_biased = fit_qhat_bank(dataset, train, bx, ba, device)
    geo = restore_metrics(cx, ca, bx, ba, biased_x=bx, biased_a=ba, nn_queries=256, seed=seed)

    true_eval_biased = _true_softmax_value(dataset, dataset["our_x"], dataset["our_a"], t_eval)
    true_eval_clean = _true_softmax_value(dataset, cx, ca, t_eval)
    biased_pol = _ope(dataset, ope, q_biased, dataset["our_x"], dataset["our_a"], t_eval, true_eval_biased, device)
    clean_pol = _ope(dataset, ope, q_biased, cx, ca, t_eval, true_eval_clean, device)

    greedy_clean = float(_policy_greedy_reward_from_embeddings(dataset, cx, ca))
    greedy_biased = float(_policy_greedy_reward_from_embeddings(dataset, bx, ba))
    return {
        "dataset": "ml",
        "seed": int(seed),
        "family": family,
        "bias": label,
        "kept_target": kept if kept is not None else np.nan,
        "signal_kept": float(dataset["world"]["signal_kept"]),
        "G1": float(geo["G1_score_corr"]),
        "logging_temperature": t_log,
        "greedy_clean": greedy_clean,
        "greedy_biased": greedy_biased,
        "greedy_drop": greedy_clean - greedy_biased,
        "eval_true_biased_policy": float(true_eval_biased),
        "eval_true_clean_policy": float(true_eval_clean),
        "biased_policy_snips_abs_err": biased_pol["snips_abs_err"],
        "biased_policy_dr_abs_err": biased_pol["dr_abs_err"],
        "biased_policy_dm_abs_err": biased_pol["dm_abs_err"],
        "biased_policy_ess": biased_pol["ess"],
        "clean_policy_snips_abs_err": clean_pol["snips_abs_err"],
        "clean_policy_dr_abs_err": clean_pol["dr_abs_err"],
        "clean_policy_dm_abs_err": clean_pol["dm_abs_err"],
        "clean_policy_ess": clean_pol["ess"],
        "n_train": N_TRAIN,
        "n_ope": N_OPE,
        "gamma": 0.0,
    }


def main() -> None:
    enable_determinism()
    device = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        for bias, kept, family in CELLS:
            row = run_cell(bias, kept, family, seed, device)
            rows.append(row)
            print(
                f"seed {seed} {row['bias']} kept={row['signal_kept']:.3f} "
                f"greedy {row['greedy_biased']:.4f}/{row['greedy_clean']:.4f} "
                f"DR biased-pol {row['biased_policy_dr_abs_err']:.5f} "
                f"DR clean-pol {row['clean_policy_dr_abs_err']:.5f} "
                f"ESS {row['biased_policy_ess']:.0f}/{row['clean_policy_ess']:.0f}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "distortion_rank_ope.csv", index=False)
    summary = (
        df.groupby(["family", "kept_target"], dropna=False, as_index=False)
        .agg(
            n=("seed", "count"),
            signal_kept=("signal_kept", "mean"),
            G1=("G1", "mean"),
            greedy_biased=("greedy_biased", "mean"),
            greedy_drop=("greedy_drop", "mean"),
            biased_policy_dr_abs_err=("biased_policy_dr_abs_err", "mean"),
            biased_policy_snips_abs_err=("biased_policy_snips_abs_err", "mean"),
            biased_policy_ess=("biased_policy_ess", "mean"),
            clean_policy_dr_abs_err=("clean_policy_dr_abs_err", "mean"),
            clean_policy_snips_abs_err=("clean_policy_snips_abs_err", "mean"),
            clean_policy_ess=("clean_policy_ess", "mean"),
        )
    )
    summary.to_csv(OUT / "distortion_rank_ope_SUMMARY.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({
        "question": "Which latent distortions move ranking and OPE?",
        "gamma": 0.0,
        "seeds": list(SEEDS),
        "n_train": N_TRAIN,
        "n_ope": N_OPE,
        "matched_kept": KEPT,
        "eval_temp_mult": EVAL_TEMP_MULT,
        "reward_model": "interaction logistic on the distorted bank",
        "policies": {
            "biased": "softmax of distorted scores at 1.5 T_log",
            "clean_fixed": "softmax of clean scores at the same numeric temperature",
        },
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
