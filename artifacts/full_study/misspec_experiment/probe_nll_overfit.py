#!/usr/bin/env python3
"""Capacity sanity for logged NLL.

1. **Tiny-batch overfit** (``--tiny-batch``): classic DL rule of thumb — can F
   drive train NLL well below ``H(ȳ)`` on ~64 labels? See
   ``training/nll_overfit_sanity.py`` / ``tests/test_nll_tiny_batch_overfit.py``.

2. **World curves** (default): train/val NLL on ML residual worlds (study DGP).
   Study Optuna exports only ``value ≈ −val_nll``; this logs train NLL too.

Usage:
  python artifacts/full_study/misspec_experiment/probe_nll_overfit.py --tiny-batch
  python artifacts/full_study/misspec_experiment/probe_nll_overfit.py --quick
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from training.nll_overfit_sanity import (
    bernoulli_entropy,
    logged_click_logits,
    run_tiny_batch_nll_overfit,
)

OUT = Path("artifacts/full_study/misspec_experiment/overfit_probe")
EMB_DIR = Path("BPR/embeddings")


def load_emb():
    return (
        np.load(EMB_DIR / "ml_user_factors.npy"),
        np.load(EMB_DIR / "ml_item_factors.npy"),
        np.load(EMB_DIR / "ml_item_bias.npy"),
    )


def _world_imports():
    """Lazy: trainer_trials is heavy; tiny-batch gate must not pay that cost."""
    from models.models import CFModel, make_policy_transform
    from training.trainer_trials import (
        _cf_model_inputs,
        _policy_temperature,
        _simulate_from_embedding_policy,
    )
    from utils.representation_bias import WorldConfig, build_world
    from utils.seeding import derive_seed, seed_everything

    return {
        "CFModel": CFModel,
        "make_policy_transform": make_policy_transform,
        "_cf_model_inputs": _cf_model_inputs,
        "_policy_temperature": _policy_temperature,
        "_simulate_from_embedding_policy": _simulate_from_embedding_policy,
        "WorldConfig": WorldConfig,
        "build_world": build_world,
        "derive_seed": derive_seed,
        "seed_everything": seed_everything,
    }


@torch.no_grad()
def nll_on(model, u, a, y, batch=8192):
    model.eval()
    total = 0.0
    n = int(u.shape[0])
    for i in range(0, n, batch):
        z = logged_click_logits(model, u[i : i + batch], a[i : i + batch])
        total += float(F.binary_cross_entropy_with_logits(z, y[i : i + batch], reduction="sum").item())
    return total / max(n, 1)


def train_curve(
    dataset,
    *,
    n_train: int,
    n_val: int,
    epochs: int,
    lr: float,
    batch_size: int,
    policy_transform: str,
    hidden: int,
    seed: int,
    device: torch.device,
    W: dict | None = None,
):
    W = W or _world_imports()
    seed_everything = W["seed_everything"]
    derive_seed = W["derive_seed"]
    seed_everything(derive_seed(seed, "overfit_probe", policy_transform, hidden, n_train))
    our_x, our_a = dataset["our_x"], dataset["our_a"]
    sim = W["_simulate_from_embedding_policy"](
        dataset, our_x, our_a, n_train + n_val, random_state=derive_seed(seed, "overfit_sim")
    )
    u_all = np.asarray(sim["users"], dtype=np.int64)
    a_all = np.asarray(sim["actions"], dtype=np.int64)
    y_all = np.asarray(sim["reward"], dtype=np.float32).reshape(-1)
    u_tr, a_tr, y_tr = u_all[:n_train], a_all[:n_train], y_all[:n_train]
    u_va, a_va, y_va = u_all[n_train:], a_all[n_train:], y_all[n_train:]

    ux, ia, pop_kw = W["_cf_model_inputs"](dataset, our_x, our_a)
    n_users, n_actions = int(ux.shape[0]), int(ia.shape[0])
    emb_dim = int(dataset["emb_dim"])
    ybar = float(y_tr.mean())
    click_b0 = float(np.log(np.clip(ybar, 1e-4, 1 - 1e-4) / (1 - np.clip(ybar, 1e-4, 1 - 1e-4))))

    ux_t = torch.as_tensor(np.asarray(ux, dtype=np.float32), device=device)
    ia_t = torch.as_tensor(np.asarray(ia, dtype=np.float32), device=device)
    pop_t = {}
    if "item_popularity" in pop_kw:
        pop_t["item_popularity"] = torch.as_tensor(
            np.asarray(pop_kw["item_popularity"], dtype=np.float32), device=device
        )
        pop_t["pop_weight"] = float(pop_kw.get("pop_weight", 0.0) or 0.0)

    model = W["CFModel"](
        n_users,
        n_actions,
        emb_dim,
        initial_user_embeddings=ux_t,
        initial_actions_embeddings=ia_t,
        user_transform=W["make_policy_transform"](policy_transform, emb_dim, hidden=hidden),
        action_transform=W["make_policy_transform"](policy_transform, emb_dim, hidden=hidden),
        temperature=W["_policy_temperature"](dataset),
        logit_scale=1.0,
        learn_logit_scale=True,
        learn_click_bias=True,
        click_bias=click_b0,
        **pop_t,
    ).to(device)

    u_t = torch.as_tensor(u_tr, device=device)
    a_t = torch.as_tensor(a_tr, device=device)
    y_t = torch.as_tensor(y_tr, device=device)
    u_v = torch.as_tensor(u_va, device=device)
    a_v = torch.as_tensor(a_va, device=device)
    y_v = torch.as_tensor(y_va, device=device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    loader = DataLoader(TensorDataset(u_t, a_t, y_t), batch_size=batch_size, shuffle=True)

    rows = []
    for ep in range(1, epochs + 1):
        model.train()
        for ub, ab, yb in loader:
            z = logged_click_logits(model, ub, ab)
            loss = F.binary_cross_entropy_with_logits(z, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tr = nll_on(model, u_t, a_t, y_t)
        va = nll_on(model, u_v, a_v, y_v)
        rows.append({"epoch": ep, "train_nll": tr, "val_nll": va, "gap_val_minus_train": va - tr})
        if ep == 1 or ep % max(1, epochs // 10) == 0 or ep == epochs:
            print(f"  ep {ep:3d}  train={tr:.4f}  val={va:.4f}  gap={va - tr:+.4f}", flush=True)

    return {
        "curve": rows,
        "ybar_train": ybar,
        "H_ybar": bernoulli_entropy(ybar),
        "final_train_nll": rows[-1]["train_nll"],
        "final_val_nll": rows[-1]["val_nll"],
        "min_train_nll": float(min(r["train_nll"] for r in rows)),
        "min_val_nll": float(min(r["val_nll"] for r in rows)),
        "max_gap": float(max(r["gap_val_minus_train"] for r in rows)),
        "n_params": int(sum(p.numel() for p in params)),
    }


def run_tiny_batch_report(out_dir: Path, seed: int = 0) -> None:
    """Pre-flight gate: can logged NLL memorize ~64 synthetic labels? (all caps)."""
    rows = []
    for cap, pt, hid in [
        ("linear", "linear", 64),
        ("mlp64", "linear+mlp", 64),
        ("mlp256", "linear+mlp", 256),
    ]:
        r = run_tiny_batch_nll_overfit(
            policy_transform=pt, hidden=hid, n=64, steps=300, lr=5e-3, seed=seed, device="cpu"
        )
        rows.append(
            {
                "cap": cap,
                "n": r.n,
                "steps": r.steps,
                "min_train_nll": r.train_nll_min,
                "final_train_nll": r.train_nll_final,
                "H_ybar": r.H_ybar,
                "train_over_H": r.train_over_H,
                "memorized": r.memorized,
                "n_params": r.n_params,
            }
        )
        print(
            f"tiny-batch {cap}: min_train={r.train_nll_min:.4f} H={r.H_ybar:.4f} "
            f"train/H={r.train_over_H:.3f} memorized={r.memorized}",
            flush=True,
        )
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "tiny_batch_summary.csv", index=False)
    ok = bool(df["memorized"].all())
    (out_dir / "tiny_batch_gate.json").write_text(
        json.dumps({"nll_can_overfit_tiny_batch": ok, "pass": ok, "rows": rows}, indent=2, default=str)
    )
    print(f"gate pass={ok} (all classes memorize tiny batch)", flush=True)
    if not ok:
        raise SystemExit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 2.0])
    ap.add_argument("--n-train", type=int, nargs="+", default=[5000, 20000])
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--tiny-batch",
        action="store_true",
        help="Classic capacity rule-of-thumb: overfit NLL on ~64 synthetic labels only",
    )
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.tiny_batch:
        run_tiny_batch_report(OUT, seed=int(args.seed))
        return
    if args.quick:
        args.n_train = [2000]
        args.n_val = 2000
        args.epochs = 40
        args.gammas = [0.0, 2.0]
    W = _world_imports()
    X, A, item_bias = load_emb()
    caps = [
        ("linear", "linear", 0),
        ("mlp64", "linear+mlp", 64),
        ("mlp256", "linear+mlp", 256),
    ]
    summary, curves = [], []
    device = torch.device(args.device)

    for g in args.gammas:
        print(f"\n=== world R* γ={g} seed={args.seed} ===", flush=True)
        rk = "none" if g <= 0 else "rstar"
        w = W["build_world"](
            X, A, "high", seed=args.seed, config=W["WorldConfig"](), item_bias=item_bias,
            residual_gamma=float(g), residual_kind=rk, residual_spec="s=1,m=4,psi=tanh",
        )
        dataset = dict(w)
        for n_tr in args.n_train:
            for cap, pt, hid in caps:
                print(f"\n-- cap={cap} n_train={n_tr} epochs={args.epochs}", flush=True)
                out = train_curve(
                    dataset,
                    n_train=int(n_tr),
                    n_val=int(args.n_val),
                    epochs=int(args.epochs),
                    lr=float(args.lr),
                    batch_size=int(args.batch_size),
                    policy_transform=pt,
                    hidden=int(hid) if hid else 64,
                    seed=int(args.seed),
                    device=device,
                    W=W,
                )
                meta = {
                    "gamma": float(g),
                    "cap": cap,
                    "n_train": int(n_tr),
                    "n_val": int(args.n_val),
                    "epochs": int(args.epochs),
                    "lr": float(args.lr),
                    "ybar_train": out["ybar_train"],
                    "H_ybar": out["H_ybar"],
                    "final_train_nll": out["final_train_nll"],
                    "final_val_nll": out["final_val_nll"],
                    "min_train_nll": out["min_train_nll"],
                    "min_val_nll": out["min_val_nll"],
                    "max_gap": out["max_gap"],
                    "n_params": out["n_params"],
                    "train_over_H": out["min_train_nll"] / max(out["H_ybar"], 1e-12),
                    "overfit_signal": bool(
                        out["max_gap"] > 0.02 and out["min_train_nll"] < out["min_val_nll"] - 0.02
                    ),
                }
                summary.append(meta)
                for r in out["curve"]:
                    curves.append({**{k: meta[k] for k in ("gamma", "cap", "n_train")}, **r})
                print(
                    f"  => min_train={out['min_train_nll']:.4f} min_val={out['min_val_nll']:.4f} "
                    f"H(ybar)={out['H_ybar']:.4f} max_gap={out['max_gap']:+.4f} "
                    f"overfit_signal={meta['overfit_signal']}",
                    flush=True,
                )

    sdf = pd.DataFrame(summary)
    cdf = pd.DataFrame(curves)
    sdf.to_csv(OUT / "summary.csv", index=False)
    cdf.to_csv(OUT / "curves.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({"args": vars(args)}, indent=2))
    cols = [
        "gamma", "cap", "n_train", "min_train_nll", "min_val_nll", "H_ybar",
        "max_gap", "train_over_H", "overfit_signal", "n_params",
    ]
    print("\n# summary", flush=True)
    print(sdf[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
