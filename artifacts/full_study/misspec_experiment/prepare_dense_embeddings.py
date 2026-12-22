#!/usr/bin/env python3
"""Density / score-ranked catalog subsets for competitive-mass probe.

Selects top users by interaction count and top items by interaction count
(fallback: mean clean bilinear score over a user subsample).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_U_ML = 6038
N_A_ML = 3533
N_A_K50 = 650  # ≈ ml items-for-50%-q-mass


def _item_scores_fallback(U: np.ndarray, A: np.ndarray, *, n_users: int = 4096, seed: int = 0) -> np.ndarray:
    """Mean clean score per item over a user subsample (no CTR calib needed)."""
    rng = np.random.default_rng(seed)
    nU = U.shape[0]
    idx = rng.choice(nU, size=min(n_users, nU), replace=False)
    # score = mean_u <x_u, a_i>
    return (U[idx] @ A.T).mean(axis=0)


def _topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = int(min(max(k, 1), scores.shape[0]))
    if k >= scores.shape[0]:
        return np.arange(scores.shape[0], dtype=np.int64)
    part = np.argpartition(scores, -k)[-k:]
    return np.sort(part.astype(np.int64))


def materialize(
    src: Path,
    dst_root: Path,
    datasets: list[str],
    *,
    n_users: int,
    n_actions: int,
    tag: str,
) -> None:
    dst = dst_root / tag
    dst.mkdir(parents=True, exist_ok=True)
    meta: dict = {"tag": tag, "n_users": n_users, "n_actions": n_actions, "datasets": {}}
    for ds in datasets:
        U = np.load(src / f"{ds}_user_factors.npy")
        A = np.load(src / f"{ds}_item_factors.npy")
        uc_path = src / f"{ds}_user_interaction_counts.npy"
        ic_path = src / f"{ds}_item_interaction_counts.npy"

        if ds == "ml" and U.shape[0] == n_users and A.shape[0] == n_actions:
            u_idx = np.arange(U.shape[0], dtype=np.int64)
            a_idx = np.arange(A.shape[0], dtype=np.int64)
            method = "identity"
        else:
            if U.shape[0] < n_users or A.shape[0] < n_actions:
                raise ValueError(f"{ds} too small for {n_users}×{n_actions}: {U.shape}/{A.shape}")
            if uc_path.exists():
                u_scores = np.load(uc_path).astype(np.float64).reshape(-1)
                u_method = "interaction_counts"
            else:
                u_scores = np.linalg.norm(U, axis=1)
                u_method = "user_norm"
            if ic_path.exists():
                a_scores = np.load(ic_path).astype(np.float64).reshape(-1)
                a_method = "interaction_counts"
            else:
                a_scores = _item_scores_fallback(U, A, seed=hash(ds) % (2**31 - 1))
                a_method = "mean_clean_score"
            u_idx = _topk_indices(u_scores, n_users)
            a_idx = _topk_indices(a_scores, n_actions)
            method = f"users={u_method},items={a_method}"

        Us, As = U[u_idx], A[a_idx]
        np.save(dst / f"{ds}_user_factors.npy", Us)
        np.save(dst / f"{ds}_item_factors.npy", As)
        np.save(dst / f"{ds}_user_idx.npy", u_idx)
        np.save(dst / f"{ds}_item_idx.npy", a_idx)
        for stem, idx in (
            ("user_metadata", u_idx),
            ("user_interaction_counts", u_idx),
            ("item_bias", a_idx),
            ("item_metadata", a_idx),
            ("item_interaction_counts", a_idx),
        ):
            p = src / f"{ds}_{stem}.npy"
            if not p.exists():
                continue
            arr = np.load(p, allow_pickle=True)
            if getattr(arr, "ndim", 0) == 0:
                continue
            if arr.shape[0] == (U.shape[0] if "user" in stem else A.shape[0]):
                np.save(dst / f"{ds}_{stem}.npy", arr[idx])
        # copy bpr meta skeleton if present
        mp = src / f"{ds}_bpr_meta.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            m = {**m, "n_users": int(Us.shape[0]), "n_items": int(As.shape[0]), "dense_tag": tag}
            (dst / f"{ds}_bpr_meta.json").write_text(json.dumps(m, indent=2))

        meta["datasets"][ds] = dict(
            src_nU=int(U.shape[0]),
            src_nA=int(A.shape[0]),
            out_nU=int(Us.shape[0]),
            out_nA=int(As.shape[0]),
            method=method,
            u_idx_head=u_idx[:5].tolist(),
            a_idx_head=a_idx[:5].tolist(),
        )
        print(f"[{tag}] {ds}: {U.shape[0]}×{A.shape[0]} → {Us.shape[0]}×{As.shape[0]} ({method})")

    (dst / "subsample_meta.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="BPR/embeddings")
    ap.add_argument("--dst-root", default="BPR/embeddings_dense")
    ap.add_argument("--datasets", nargs="+", default=["ml", "anime", "kuairand", "kuairec"])
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["dense_mlsize", "head650"],
        choices=["dense_mlsize", "head650"],
    )
    args = ap.parse_args()
    src, root = Path(args.src), Path(args.dst_root)
    for tag in args.variants:
        if tag == "dense_mlsize":
            materialize(src, root, args.datasets, n_users=N_U_ML, n_actions=N_A_ML, tag=tag)
        elif tag == "head650":
            materialize(src, root, args.datasets, n_users=N_U_ML, n_actions=N_A_K50, tag=tag)


if __name__ == "__main__":
    main()
