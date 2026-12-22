"""Per-user top-K candidate sets for matched decision-problem probes.

``C(u)`` = top-K items by a score matrix (default: clean bilinear). When attached to a
dataset as ``candidate_idx`` with shape ``(n_users, K)``, greedy / softmax value helpers
and ``Policy`` (if given the same index) restrict support to ``C(u)``.
"""
from __future__ import annotations

import numpy as np


def topk_indices_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """``(n_users, k)`` item indices of the largest ``k`` scores per row (unsorted within row)."""
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2-D, got {scores.shape}")
    n_u, n_a = scores.shape
    k = int(k)
    if k <= 0 or k > n_a:
        raise ValueError(f"k must be in 1..n_actions ({n_a}), got {k}")
    if k == n_a:
        return np.broadcast_to(np.arange(n_a, dtype=np.int64), (n_u, n_a)).copy()
    # argpartition: k largest, order undefined within the block
    idx = np.argpartition(scores, n_a - k, axis=1)[:, n_a - k :].astype(np.int64)
    return idx


def build_clean_topk(dataset: dict, k: int, *, user_chunk: int = 2048) -> np.ndarray:
    """Top-K by clean env embeddings ``env.emb_x @ env.emb_a.T`` (chunked)."""
    env = dataset["env"]
    x = np.asarray(env.emb_x, dtype=np.float32)
    a = np.asarray(env.emb_a, dtype=np.float32)
    n_u, n_a = int(x.shape[0]), int(a.shape[0])
    k = int(k)
    out = np.empty((n_u, k), dtype=np.int64)
    a_t = a.T
    for u0 in range(0, n_u, int(user_chunk)):
        u1 = min(u0 + int(user_chunk), n_u)
        out[u0:u1] = topk_indices_from_scores(x[u0:u1] @ a_t, k)
    return out


def attach_topk_candidates(dataset: dict, k: int, *, source: str = "clean") -> dict:
    """Attach ``candidate_idx`` / ``candidate_k`` / ``candidate_source``; returns dataset."""
    if source != "clean":
        raise ValueError(f"only source='clean' is implemented, got {source!r}")
    k = int(k)
    n_a = int(dataset["n_actions"])
    if k >= n_a:
        # full catalog — no restriction
        dataset.pop("candidate_idx", None)
        dataset["candidate_k"] = n_a
        dataset["candidate_source"] = "full"
        return dataset
    dataset["candidate_idx"] = build_clean_topk(dataset, k)
    dataset["candidate_k"] = k
    dataset["candidate_source"] = source
    return dataset


def masked_row_argmax(logits: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Argmax of ``logits[u, cand[u]]`` mapped back to item ids. ``logits (n, A)``, ``cand (n, K)``."""
    n = int(logits.shape[0])
    rows = np.arange(n)
    scores = logits[rows[:, None], cand]
    j = scores.argmax(axis=1)
    return cand[rows, j]
