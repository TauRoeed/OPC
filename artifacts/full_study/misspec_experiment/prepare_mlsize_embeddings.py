#!/usr/bin/env python3
"""Materialize ML-sized (6038×3533) factor subsets for multi-ds probe."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

N_U_ML = 6038
N_A_ML = 3533


def _rng(ds: str) -> np.random.Generator:
    # stable per-dataset subsample (hashlib — not PYTHONHASHSEED-dependent)
    import hashlib

    digest = hashlib.sha256(f"mlsize_subsample|{ds}|{N_U_ML}|{N_A_ML}".encode()).digest()
    s = int.from_bytes(digest[:8], "little") % (2**31 - 1)
    return np.random.default_rng(s)


def materialize(src: Path, dst: Path, datasets: list[str]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    meta = {}
    for ds in datasets:
        U = np.load(src / f"{ds}_user_factors.npy")
        A = np.load(src / f"{ds}_item_factors.npy")
        rng = _rng(ds)
        if ds == "ml":
            # exact copy — regression
            u_idx = np.arange(U.shape[0])
            a_idx = np.arange(A.shape[0])
            assert U.shape[0] == N_U_ML and A.shape[0] == N_A_ML
        else:
            if U.shape[0] < N_U_ML or A.shape[0] < N_A_ML:
                raise ValueError(f"{ds} too small: {U.shape} / {A.shape}")
            u_idx = np.sort(rng.choice(U.shape[0], size=N_U_ML, replace=False))
            a_idx = np.sort(rng.choice(A.shape[0], size=N_A_ML, replace=False))
        Us = U[u_idx]
        As = A[a_idx]
        np.save(dst / f"{ds}_user_factors.npy", Us)
        np.save(dst / f"{ds}_item_factors.npy", As)
        np.save(dst / f"{ds}_user_idx.npy", u_idx)
        np.save(dst / f"{ds}_item_idx.npy", a_idx)
        # optional companions if present (sliced consistently)
        for stem, idx, axis in (
            ("user_metadata", u_idx, 0),
            ("user_interaction_counts", u_idx, 0),
            ("item_bias", a_idx, 0),
            ("item_metadata", a_idx, 0),
        ):
            p = src / f"{ds}_{stem}.npy"
            if p.exists():
                arr = np.load(p, allow_pickle=True)
                if arr.ndim == 0:
                    continue
                if arr.shape[0] == (U.shape[0] if axis == 0 and "user" in stem else A.shape[0]):
                    np.save(dst / f"{ds}_{stem}.npy", arr[idx])
        meta[ds] = dict(
            src_nU=int(U.shape[0]),
            src_nA=int(A.shape[0]),
            out_nU=int(Us.shape[0]),
            out_nA=int(As.shape[0]),
            u_idx_hash=int(u_idx[:5].sum()) if len(u_idx) else 0,
            a_idx_hash=int(a_idx[:5].sum()) if len(a_idx) else 0,
        )
        print(f"{ds}: {U.shape}×{A.shape[0]} → {Us.shape} / items {As.shape[0]}")
    import json

    (dst / "subsample_meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="BPR/embeddings")
    ap.add_argument("--dst", default="BPR/embeddings_mlsize")
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["ml", "anime", "myket", "kuairand", "kuairec"],
    )
    args = ap.parse_args()
    materialize(Path(args.src), Path(args.dst), list(args.datasets))


if __name__ == "__main__":
    main()
