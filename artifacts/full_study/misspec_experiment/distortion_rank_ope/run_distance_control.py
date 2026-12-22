"""Separate policy-distribution distance from vector bias in off-policy evaluation.

The earlier fixed-policy comparison changed two things at once: the logger moved
with the distorted scores, and the reward model was fit on those distorted vectors.

This trial crosses those two factors.

- same_policies: logs and both policies come from the clean scores. Only the
  reward-model features switch between clean vectors and distorted vectors.
  Effective sample size is then identical, so any error change is the vector bias.
- same_features: the reward model stays on the clean vectors. The logger is either
  the clean logger or the distorted logger, and the target policy is the same
  clean-score eval policy. Any error change is the policy-distribution gap.

Gamma is 0. Seeds 100-102. MovieLens. 100k train logs, 20k evaluation logs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from training.embedding_restore_dmdr import EVAL_TEMP_MULT, _true_softmax_value, fit_qhat_bank, ope_fixed_policy
from training.embedding_restore_oracle import taste_slice
from training.run_full_study import build_condition_world
from training.trainer_trials import _policy_temperature, _simulate_from_embedding_policy
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import get_train_data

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


def _logs(dataset, ux, ua, seed, tag):
    n_logs = N_TRAIN + N_OPE
    sim = _simulate_from_embedding_policy(
        dataset, ux, ua, n_logs,
        random_state=int(derive_seed(seed, tag, n_logs)),
    )
    train = get_train_data(int(dataset["n_actions"]), N_TRAIN, sim, np.arange(N_TRAIN), ux)
    ope = get_train_data(int(dataset["n_actions"]), N_OPE, sim, np.arange(N_TRAIN, n_logs), ux)
    return train, ope


def _eval(dataset, ope, q, ux, ua, temperature, true_v, device):
    return ope_fixed_policy(
        dataset, ope, q, device,
        ux_pol=ux, ua_pol=ua, temperature=temperature, true_v=true_v,
    )


def main() -> None:
    enable_determinism()
    device = torch.device("cpu")
    rows = []
    for seed in SEEDS:
        seed_everything(seed)
        clean, _, _, _ = build_condition_world("ml", EMB, "none", 0.05, seed)
        cx, ca, _, _ = taste_slice(clean)
        t_eval = float(EVAL_TEMP_MULT) * float(_policy_temperature(clean))
        true_v = _true_softmax_value(clean, cx, ca, t_eval)
        clean_train, clean_ope = _logs(clean, cx, ca, seed, "distance_control_clean_logs")
        q_clean_on_clean_logs = fit_qhat_bank(clean, clean_train, cx, ca, device)

        for bias, kept, family in CELLS:
            opts = {} if kept is None else {"bias_kept_target": float(kept)}
            seed_everything(seed)
            distorted, _, _, label = build_condition_world(
                "ml", EMB, bias, 0.05, seed, world_options=opts,
            )
            dx, da, bx, ba = taste_slice(distorted)
            # Clean factors are a property of the dataset and seed, not of the bias draw.
            if not (np.allclose(dx, cx) and np.allclose(da, ca)):
                raise RuntimeError(f"clean factors changed under {label} seed {seed}")

            # Same policies and same clean logs. Only the reward-model bank changes.
            q_biased_on_clean_logs = fit_qhat_bank(clean, clean_train, bx, ba, device)
            for feature_bank, q in (("clean", q_clean_on_clean_logs), ("biased", q_biased_on_clean_logs)):
                est = _eval(clean, clean_ope, q, cx, ca, t_eval, true_v, device)
                rows.append({
                    "seed": seed,
                    "family": family,
                    "bias": label,
                    "kept_target": kept if kept is not None else np.nan,
                    "control": "same_policies",
                    "logger": "clean",
                    "feature_bank": feature_bank,
                    "true_v": true_v,
                    "snips_abs_err": est["snips_abs_err"],
                    "dr_abs_err": est["dr_abs_err"],
                    "dm_abs_err": est["dm_abs_err"],
                    "ess": est["ess"],
                })

            # Same clean features and same target policy. Only the logger changes.
            dist_train, dist_ope = _logs(
                distorted, distorted["our_x"], distorted["our_a"], seed, "distance_control_distorted_logs",
            )
            q_clean_on_dist_logs = fit_qhat_bank(distorted, dist_train, cx, ca, device)
            q_biased_on_dist_logs = fit_qhat_bank(distorted, dist_train, bx, ba, device)
            for logger_name, ope_rows, q, feature_bank in (
                ("clean", clean_ope, q_clean_on_clean_logs, "clean"),
                ("distorted", dist_ope, q_clean_on_dist_logs, "clean"),
                ("distorted", dist_ope, q_biased_on_dist_logs, "biased"),
            ):
                est = _eval(clean, ope_rows, q, cx, ca, t_eval, true_v, device)
                rows.append({
                    "seed": seed,
                    "family": family,
                    "bias": label,
                    "kept_target": kept if kept is not None else np.nan,
                    "control": "logger_or_features",
                    "logger": logger_name,
                    "feature_bank": feature_bank,
                    "true_v": true_v,
                    "snips_abs_err": est["snips_abs_err"],
                    "dr_abs_err": est["dr_abs_err"],
                    "dm_abs_err": est["dm_abs_err"],
                    "ess": est["ess"],
                })
            last = rows[-1]
            print(
                f"seed {seed} {label}: distorted logger + clean features "
                f"DR {last['dr_abs_err']:.5f} ESS {last['ess']:.0f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "distance_control.csv", index=False)
    summary = (
        df.groupby(["control", "family", "kept_target", "logger", "feature_bank"], dropna=False, as_index=False)
        .agg(
            dr_abs_err=("dr_abs_err", "mean"),
            snips_abs_err=("snips_abs_err", "mean"),
            dm_abs_err=("dm_abs_err", "mean"),
            ess=("ess", "mean"),
        )
    )
    summary.to_csv(OUT / "distance_control_SUMMARY.csv", index=False)
    (OUT / "distance_control_meta.json").write_text(json.dumps({
        "question": "Is the fixed-policy OPE error from policy-distribution distance or from vector bias?",
        "target_policy": "softmax of clean scores at 1.5 times the undistorted logging temperature",
        "seeds": list(SEEDS),
        "n_train": N_TRAIN,
        "n_ope": N_OPE,
        "gamma": 0.0,
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
