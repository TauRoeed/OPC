#!/usr/bin/env python3
"""Keep all users; subsample items to MovieLens nA=3533 (P1 items-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

N_A_ML = 3533


def _rng(ds: str) -> np.random.Generator:
    digest = hashlib.sha256(f"items_ml_subsample|{ds}|{N_A_ML}".encode()).digest()
    s = int.from_bytes(digest[:8], "little") % (2**31 - 1)
    return np.random.default_rng(s)


def materialize(src: Path, dst: Path, datasets: list[str]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    meta: dict = {}
    for ds in datasets:
        U = np.load(src / f"{ds}_user_factors.npy")
        A = np.load(src / f"{ds}_item_factors.npy")
        if ds == "ml" or A.shape[0] == N_A_ML:
            a_idx = np.arange(A.shape[0], dtype=np.int64)
        else:
            if A.shape[0] < N_A_ML:
                raise ValueError(f"{ds} nA={A.shape[0]} < {N_A_ML}")
            a_idx = np.sort(_rng(ds).choice(A.shape[0], size=N_A_ML, replace=False))
        Us, As = U, A[a_idx]
        np.save(dst / f"{ds}_user_factors.npy", Us)
        np.save(dst / f"{ds}_item_factors.npy", As)
        np.save(dst / f"{ds}_item_idx.npy", a_idx)
        for stem in ("item_bias", "item_metadata", "item_interaction_counts"):
            p = src / f"{ds}_{stem}.npy"
            if p.exists():
                arr = np.load(p, allow_pickle=True)
                if getattr(arr, "ndim", 0) >= 1 and arr.shape[0] == A.shape[0]:
                    np.save(dst / f"{ds}_{stem}.npy", arr[a_idx])
        for stem in ("user_metadata", "user_interaction_counts"):
            p = src / f"{ds}_{stem}.npy"
            if p.exists():
                arr = np.load(p, allow_pickle=True)
                if getattr(arr, "ndim", 0) >= 1 and arr.shape[0] == U.shape[0]:
                    np.save(dst / f"{ds}_{stem}.npy", arr)
        meta[ds] = dict(
            src_nU=int(U.shape[0]), src_nA=int(A.shape[0]),
            out_nU=int(Us.shape[0]), out_nA=int(As.shape[0]),
            a_idx_head=a_idx[:5].tolist(),
        )
        print(f"[items_ml] {ds}: {U.shape[0]}×{A.shape[0]} → {Us.shape[0]}×{As.shape[0]}")
    (dst / "subsample_meta.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="BPR/embeddings")
    ap.add_argument("--dst", default="BPR/embeddings_items_ml")
    ap.add_argument("--datasets", nargs="+", default=["ml", "anime", "kuairand", "kuairec"])
    args = ap.parse_args()
    materialize(Path(args.src), Path(args.dst), list(args.datasets))


if __name__ == "__main__":
    main()
