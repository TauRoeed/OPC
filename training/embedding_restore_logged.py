"""Phase 2 — logged affine restore (PROTOCOL_DRAFT_embedding_restore.md §6).

Train per-side maps ``f(z)=(I+D)z+b`` from logged clicks + known ``π0``. Clean embeddings
are used only at eval (G1–G4, D1). Forbidden as a train signal.

Objectives (v0, not locked):
  - ``nll``: BCE of ``σ(scale · x'_u · a'_a + offset)`` on logged ``(u, a, r)``
  - ``ipw``: same BCE, clipped IPS weights from ``π0``

Usage:
  python -m training.embedding_restore_logged \\
    --datasets ml --emb-dir BPR/embeddings_mlsize \\
    --bias-configs medium/none/none high/none/none medium \\
    --n-logs 25000 100000 --objectives nll ipw \\
    --out artifacts/full_study/misspec_experiment/embedding_restore_phase2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.embedding_restore_oracle import oracle_restore_row, taste_slice
from training.run_full_study import build_condition_world
from training.trainer_trials import _simulate_from_embedding_policy
from utils.embedding_restore_metrics import pairwise_scores, restore_metrics
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.seeding import derive_seed, enable_determinism, seed_everything

DEFAULT_STEPS = 2500
DEFAULT_BATCH = 4096
DEFAULT_LR = 3e-3
DEFAULT_CLIP = 20.0
DEFAULT_HOLD_FRAC = 0.2


class AffineRestore(nn.Module):
    """Per-side affine restore + click-scale. Starts at identity (logger banks)."""

    def __init__(self, emb_dim: int, *, scale0: float = 1.0, offset0: float = 0.0):
        super().__init__()
        d = int(emb_dim)
        self.delta_u = nn.Parameter(torch.zeros(d, d))
        self.bias_u = nn.Parameter(torch.zeros(d))
        self.delta_a = nn.Parameter(torch.zeros(d, d))
        self.bias_a = nn.Parameter(torch.zeros(d))
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(max(scale0, 1e-3))), dtype=torch.float32))
        self.offset = nn.Parameter(torch.tensor(float(offset0), dtype=torch.float32))

    def users(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.linear(x, self.delta_u, self.bias_u)

    def items(self, a: torch.Tensor) -> torch.Tensor:
        return a + F.linear(a, self.delta_a, self.bias_a)

    def logits(self, xu: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
        score = (self.users(xu) * self.items(xa)).sum(dim=-1)
        return torch.exp(self.log_scale) * score + self.offset

    def materialize(self, bx: np.ndarray, ba: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
        self.eval()
        with torch.no_grad():
            xu = self.users(torch.as_tensor(bx, dtype=torch.float32, device=device))
            xa = self.items(torch.as_tensor(ba, dtype=torch.float32, device=device))
        return xu.detach().cpu().numpy(), xa.detach().cpu().numpy()


def _ips_weights(pscore: np.ndarray, clip: float) -> np.ndarray:
    w = np.minimum(1.0 / np.maximum(np.asarray(pscore, dtype=np.float64), 1e-12), float(clip))
    w /= max(float(w.mean()), 1e-12)
    return w.astype(np.float32)


def _split_logs(n: int, hold_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(derive_seed(seed, "restore_split"))
    idx = rng.permutation(n)
    n_hold = max(1, int(round(n * float(hold_frac))))
    hold, train = idx[:n_hold], idx[n_hold:]
    if len(train) == 0:
        raise ValueError("hold_frac too large: empty train split")
    return train, hold


def fit_logged_restore(
    bx: np.ndarray,
    ba: np.ndarray,
    users: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    pscores: np.ndarray,
    *,
    objective: str = "nll",
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH,
    lr: float = DEFAULT_LR,
    clip: float = DEFAULT_CLIP,
    seed: int = 0,
    scale0: float = 1.0,
    offset0: float = 0.0,
    device=None,
) -> AffineRestore:
    """Fit identity-started affine maps from logs. Returns the trained module."""
    objective = str(objective).lower()
    if objective not in ("nll", "ipw"):
        raise ValueError(f"objective must be nll or ipw, got {objective!r}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(derive_seed(seed, "logged_restore", objective))
    model = AffineRestore(int(bx.shape[1]), scale0=scale0, offset0=offset0).to(device)
    bx_t = torch.as_tensor(np.asarray(bx, dtype=np.float32), device=device)
    ba_t = torch.as_tensor(np.asarray(ba, dtype=np.float32), device=device)
    u = torch.as_tensor(np.asarray(users, dtype=np.int64), device=device)
    a = torch.as_tensor(np.asarray(actions, dtype=np.int64), device=device)
    r = torch.as_tensor(np.asarray(rewards, dtype=np.float32), device=device)
    w_np = _ips_weights(pscores, clip) if objective == "ipw" else np.ones(len(rewards), dtype=np.float32)
    w = torch.as_tensor(w_np, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    n = int(u.shape[0])
    bs = min(int(batch_size), n)
    rng = np.random.default_rng(derive_seed(seed, "logged_restore_batches", objective))
    model.train()
    for _ in range(int(steps)):
        idx = torch.as_tensor(rng.integers(0, n, size=bs), device=device)
        logits = model.logits(bx_t[u[idx]], ba_t[a[idx]])
        per = F.binary_cross_entropy_with_logits(logits, r[idx], reduction="none")
        loss = (per * w[idx]).mean()
        # stay near identity unless logs pull the maps
        loss = loss + 1e-4 * (
            model.delta_u.pow(2).mean() + model.delta_a.pow(2).mean()
            + model.bias_u.pow(2).mean() + model.bias_a.pow(2).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


def _fit_scale_offset(scores: np.ndarray, rewards: np.ndarray) -> tuple[float, float]:
    """Logistic calibration of a 1-d score: minimize BCE of σ(s·score + c)."""
    from sklearn.linear_model import LogisticRegression

    s = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(rewards, dtype=np.int32)
    if y.min() == y.max():
        p = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
        return 0.0, float(np.log(p / (1.0 - p)))
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
    clf.fit(s, y)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def holdout_bce_brier(scores: np.ndarray, rewards: np.ndarray, scale: float, offset: float) -> tuple[float, float]:
    z = np.clip(float(scale) * np.asarray(scores, dtype=np.float64) + float(offset), -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    y = np.asarray(rewards, dtype=np.float64)
    bce = float(-np.mean(y * np.log(np.maximum(p, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-12))))
    brier = float(np.mean((p - y) ** 2))
    return bce, brier


def d1_linear_q(
    scores_train: np.ndarray,
    r_train: np.ndarray,
    scores_hold: np.ndarray,
    r_hold: np.ndarray,
) -> dict[str, float]:
    scale, offset = _fit_scale_offset(scores_train, r_train)
    bce, brier = holdout_bce_brier(scores_hold, r_hold, scale, offset)
    return {"scale": scale, "offset": offset, "holdout_bce": bce, "holdout_brier": brier}


def logged_restore_row(
    dataset: dict,
    *,
    bias_label: str,
    seed: int,
    n_logs: int,
    objective: str,
    steps: int,
    lr: float,
    clip: float,
    nn_queries: int,
    hold_frac: float,
    device=None,
) -> dict:
    cx, ca, bx, ba = taste_slice(dataset)
    # logger uses full our_x/our_a (popularity column included when present)
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], int(n_logs),
        random_state=int(derive_seed(seed, "restore_logs", n_logs)),
    )
    users = np.asarray(sim["users"], dtype=np.int64)
    actions = np.asarray(sim["actions"], dtype=np.int64)
    rewards = np.asarray(sim["reward"], dtype=np.float32)
    pscores = np.asarray(sim["pscore"], dtype=np.float32)
    train_idx, hold_idx = _split_logs(len(users), hold_frac, seed)

    model = fit_logged_restore(
        bx, ba, users[train_idx], actions[train_idx], rewards[train_idx], pscores[train_idx],
        objective=objective, steps=steps, lr=lr, clip=clip, seed=seed,
        scale0=float(dataset["env"].scale), offset0=float(dataset["env"].offset),
        device=device,
    )
    dev = next(model.parameters()).device
    rx, ra = model.materialize(bx, ba, dev)
    m = restore_metrics(cx, ca, rx, ra, biased_x=bx, biased_a=ba, nn_queries=nn_queries, seed=seed)

    o1 = oracle_restore_row(dataset, bias_label=bias_label, seed=seed, nn_queries=nn_queries)

    s_b = pairwise_scores(bx, ba)
    s_r = pairwise_scores(rx, ra)
    d1_b = d1_linear_q(
        s_b[users[train_idx], actions[train_idx]], rewards[train_idx],
        s_b[users[hold_idx], actions[hold_idx]], rewards[hold_idx],
    )
    d1_r = d1_linear_q(
        s_r[users[train_idx], actions[train_idx]], rewards[train_idx],
        s_r[users[hold_idx], actions[hold_idx]], rewards[hold_idx],
    )

    m.update(
        bias=bias_label,
        seed=int(seed),
        n_logs=int(n_logs),
        objective=str(objective),
        n_train=int(len(train_idx)),
        n_hold=int(len(hold_idx)),
        mean_reward=float(rewards.mean()),
        o1_G1=float(o1["G1_score_corr"]),
        gap_G1_to_o1=float(o1["G1_score_corr"] - m["G1_score_corr"]),
        d1_biased_bce=d1_b["holdout_bce"],
        d1_restored_bce=d1_r["holdout_bce"],
        d1_bce_lift=float(d1_b["holdout_bce"] - d1_r["holdout_bce"]),
        d1_biased_brier=d1_b["holdout_brier"],
        d1_restored_brier=d1_r["holdout_brier"],
        restore_mse_users=float(np.mean((rx.astype(np.float64) - cx.astype(np.float64)) ** 2)),
        restore_mse_items=float(np.mean((ra.astype(np.float64) - ca.astype(np.float64)) ** 2)),
    )
    return m


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["ml"])
    p.add_argument("--emb-dir", type=Path, default=Path("BPR/embeddings_mlsize"))
    p.add_argument("--seeds", nargs="+", type=int, default=[100])
    p.add_argument("--ctr", type=float, default=0.05)
    p.add_argument("--n-logs", nargs="+", type=int, default=[25000, 100000])
    p.add_argument("--objectives", nargs="+", default=["nll", "ipw"])
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--clip", type=float, default=DEFAULT_CLIP)
    p.add_argument("--hold-frac", type=float, default=DEFAULT_HOLD_FRAC)
    p.add_argument("--nn-queries", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("artifacts/full_study/misspec_experiment/embedding_restore_phase2"))
    add_world_arguments(
        p,
        bias_default=("medium/none/none", "high/none/none", "medium"),
    )
    args = p.parse_args(argv)
    enable_determinism()
    args.out.mkdir(parents=True, exist_ok=True)
    world_opts = world_options_from_args(args)
    biases = resolve_bias_configs(args.bias_configs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for ds in args.datasets:
        for seed in args.seeds:
            for bias in biases:
                seed_everything(seed)
                dataset, _, _, label = build_condition_world(
                    ds, args.emb_dir, bias, args.ctr, seed, world_options=world_opts,
                )
                for n_logs in args.n_logs:
                    for obj in args.objectives:
                        row = logged_restore_row(
                            dataset, bias_label=label, seed=seed, n_logs=int(n_logs),
                            objective=obj, steps=args.steps, lr=args.lr, clip=args.clip,
                            nn_queries=args.nn_queries, hold_frac=args.hold_frac, device=device,
                        )
                        row["dataset"] = ds
                        rows.append(row)
                        print(
                            f"{ds} seed={seed} {label} N={n_logs} {obj}: "
                            f"G1 {row['G1_score_corr']:.3f} (biased {row['baseline_G1_score_corr']:.3f}, "
                            f"O1 {row['o1_G1']:.3f}) Δ={row['delta_G1_vs_biased']:+.3f} "
                            f"D1 BCE {row['d1_restored_bce']:.4f} vs {row['d1_biased_bce']:.4f}",
                            flush=True,
                        )
    df = pd.DataFrame(rows)
    csv_path = args.out / "logged_restore.csv"
    df.to_csv(csv_path, index=False)
    summary = (
        df.groupby(["dataset", "bias", "n_logs", "objective"], as_index=False)
        .agg(
            G1=("G1_score_corr", "mean"),
            G1_biased=("baseline_G1_score_corr", "mean"),
            G1_o1=("o1_G1", "mean"),
            delta_G1=("delta_G1_vs_biased", "mean"),
            gap_to_o1=("gap_G1_to_o1", "mean"),
            G3_users=("G3_procrustes_mse_users", "mean"),
            G4_users=("G4_nn_users", "mean"),
            d1_bce_restored=("d1_restored_bce", "mean"),
            d1_bce_biased=("d1_biased_bce", "mean"),
            d1_bce_lift=("d1_bce_lift", "mean"),
        )
    )
    summary_path = args.out / "logged_restore_SUMMARY.csv"
    summary.to_csv(summary_path, index=False)
    meta = {
        "protocol": "PROTOCOL_DRAFT_embedding_restore.md Phase 2",
        "class": "global affine (I+D)z+b per side",
        "primary_metric": "G1/G2 mean user score-corr vs clean",
        "objectives": list(args.objectives),
        "n_logs": list(args.n_logs),
        "steps": args.steps,
        "lr": args.lr,
        "clip": args.clip,
        "datasets": args.datasets,
        "seeds": args.seeds,
        "bias_configs": list(biases),
        "emb_dir": str(args.emb_dir),
        "n_rows": len(df),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nWrote {csv_path}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
