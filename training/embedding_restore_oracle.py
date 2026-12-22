"""Phase 1 — oracle restore ceiling (PROTOCOL_DRAFT_embedding_restore.md §6).

Supervised affine maps biased -> clean embeddings in the same class as policy ``linear``:
``f(z)=(I+D)z+b`` (unrestricted affine). No logs — clean emb is visible.
Reports G1–G4 vs biased baseline so we know which bias types a global linear restore can hit.

Usage:
  python -m training.embedding_restore_oracle \\
    --datasets ml --emb-dir BPR/embeddings_mlsize \\
    --bias-configs none warp/none/none:medium group/none/none:medium \\
                   none/none/vector:medium medium \\
    --out artifacts/full_study/misspec_experiment/embedding_restore_phase1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.run_full_study import build_condition_world
from utils.embedding_restore_metrics import restore_metrics
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.seeding import enable_determinism, seed_everything


def fit_affine(src: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares src @ A + b ≈ tgt. Returns (A, b)."""
    s = np.asarray(src, dtype=np.float64)
    t = np.asarray(tgt, dtype=np.float64)
    n, d = s.shape
    ones = np.ones((n, 1), dtype=np.float64)
    coef, *_ = np.linalg.lstsq(np.hstack([s, ones]), t, rcond=None)
    return coef[:d], coef[d]


def apply_affine(src: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(src, dtype=np.float64) @ A + b).astype(np.float32)


def taste_slice(dataset: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clean / biased taste factors (drop popularity column if present)."""
    d = int(dataset["world"]["taste_dim"]) if "world" in dataset and "taste_dim" in dataset["world"] else None
    cx = np.asarray(dataset["env"].emb_x, dtype=np.float32)
    ca = np.asarray(dataset["env"].emb_a, dtype=np.float32)
    bx = np.asarray(dataset["our_x"], dtype=np.float32)
    ba = np.asarray(dataset["our_a"], dtype=np.float32)
    if d is None:
        d = min(cx.shape[1], bx.shape[1])
        if dataset.get("pop_column"):
            d = bx.shape[1] - 1
    return cx[:, :d], ca[:, :d], bx[:, :d], ba[:, :d]


def oracle_restore_row(dataset: dict, *, bias_label: str, seed: int, nn_queries: int) -> dict:
    cx, ca, bx, ba = taste_slice(dataset)
    Au, bu = fit_affine(bx, cx)
    Aa, ba_ = fit_affine(ba, ca)
    rx, ra = apply_affine(bx, Au, bu), apply_affine(ba, Aa, ba_)
    m = restore_metrics(cx, ca, rx, ra, biased_x=bx, biased_a=ba, nn_queries=nn_queries, seed=seed)
    # residual Frobenius after restore (should be ~0 for warp-only invertible maps up to noise)
    m.update(
        bias=bias_label,
        seed=int(seed),
        n_users=int(cx.shape[0]),
        n_items=int(ca.shape[0]),
        emb_dim=int(cx.shape[1]),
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
    p.add_argument("--nn-queries", type=int, default=512)
    p.add_argument("--out", type=Path, default=Path("artifacts/full_study/misspec_experiment/embedding_restore_phase1"))
    add_world_arguments(
        p,
        bias_default=(
            "none",
            "medium/none/none",
            "none/medium/none",
            "none/none/medium",
            "medium",
            "high/none/none",
            "none/none/high",
            "high",
        ),
    )
    args = p.parse_args(argv)
    enable_determinism()
    args.out.mkdir(parents=True, exist_ok=True)
    world_opts = world_options_from_args(args)
    biases = resolve_bias_configs(args.bias_configs)
    rows = []
    for ds in args.datasets:
        for seed in args.seeds:
            for bias in biases:
                seed_everything(seed)
                dataset, _, _, label = build_condition_world(
                    ds, args.emb_dir, bias, args.ctr, seed, world_options=world_opts,
                )
                row = oracle_restore_row(dataset, bias_label=label, seed=seed, nn_queries=args.nn_queries)
                row["dataset"] = ds
                rows.append(row)
                print(
                    f"{ds} seed={seed} {label}: "
                    f"G1 {row['G1_score_corr']:.3f} (biased {row['baseline_G1_score_corr']:.3f}) "
                    f"Δ={row['delta_G1_vs_biased']:+.3f}  "
                    f"G3u {row['G3_procrustes_mse_users']:.4g}←{row['baseline_G3_mse_users']:.4g}",
                    flush=True,
                )
    df = pd.DataFrame(rows)
    csv_path = args.out / "oracle_restore_ceilings.csv"
    df.to_csv(csv_path, index=False)
    summary = (
        df.groupby(["dataset", "bias"], as_index=False)
        .agg(
            G1=("G1_score_corr", "mean"),
            G1_biased=("baseline_G1_score_corr", "mean"),
            delta_G1=("delta_G1_vs_biased", "mean"),
            G3_users=("G3_procrustes_mse_users", "mean"),
            G3_users_biased=("baseline_G3_mse_users", "mean"),
            G4_users=("G4_nn_users", "mean"),
            G4_users_biased=("baseline_G4_nn_users", "mean"),
            restore_mse_users=("restore_mse_users", "mean"),
        )
    )
    summary_path = args.out / "oracle_restore_ceilings_SUMMARY.csv"
    summary.to_csv(summary_path, index=False)
    meta = {
        "protocol": "PROTOCOL_DRAFT_embedding_restore.md Phase 1",
        "class": "global affine (I+D)z+b / unrestricted Ax+b",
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
