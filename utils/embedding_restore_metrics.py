"""Geometry metrics for embedding restore (PROTOCOL_DRAFT_embedding_restore.md).

Primary success is agreement with clean BPR latents — not policy value.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _as2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected 2d embeddings, got shape {x.shape}")
    return x


def pairwise_scores(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """(n_users, n_items) dot-product scores."""
    return _as2d(x) @ _as2d(a).T


def mean_user_score_corr(scores: np.ndarray, scores_ref: np.ndarray) -> float:
    """G1/G2 building block: mean over users of corr across items vs reference scores."""
    s = np.asarray(scores, dtype=np.float64)
    r = np.asarray(scores_ref, dtype=np.float64)
    if s.shape != r.shape:
        raise ValueError(f"score shape mismatch {s.shape} vs {r.shape}")
    corrs = []
    for i in range(s.shape[0]):
        si, ri = s[i], r[i]
        if np.std(si) < 1e-12 or np.std(ri) < 1e-12:
            continue
        c = np.corrcoef(si, ri)[0, 1]
        if np.isfinite(c):
            corrs.append(float(c))
    return float(np.mean(corrs)) if corrs else float("nan")


def procrustes_mse(cand: np.ndarray, ref: np.ndarray) -> tuple[float, np.ndarray]:
    """Orthogonal Procrustes: min_R ||cand R - ref||_F^2 / (n·d). Returns (mse, R)."""
    c, r = _as2d(cand), _as2d(ref)
    if c.shape != r.shape:
        raise ValueError(f"shape mismatch {c.shape} vs {r.shape}")
    # SVD of cand^T ref
    u, _, vt = np.linalg.svd(c.T @ r, full_matrices=False)
    R = u @ vt
    aligned = c @ R
    mse = float(np.mean((aligned - r) ** 2))
    return mse, R


def nn_consistency(
    cand: np.ndarray,
    ref: np.ndarray,
    *,
    k: int = 10,
    n_query: int = 512,
    seed: int = 0,
) -> float:
    """Fraction of ref k-NN recovered in cand space (cosine), averaged over query rows."""
    c, r = _as2d(cand), _as2d(ref)
    n = c.shape[0]
    k = int(min(k, n - 1))
    rng = np.random.default_rng(seed)
    q = rng.choice(n, size=min(n_query, n), replace=False)

    def _norm(m):
        nrm = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(nrm, 1e-12)

    cn, rn = _norm(c), _norm(r)
    hits = []
    for i in q:
        # similarities to all others
        sim_r = rn @ rn[i]
        sim_c = cn @ cn[i]
        sim_r[i] = -np.inf
        sim_c[i] = -np.inf
        nn_r = set(np.argpartition(-sim_r, k)[:k].tolist())
        nn_c = set(np.argpartition(-sim_c, k)[:k].tolist())
        hits.append(len(nn_r & nn_c) / float(k))
    return float(np.mean(hits)) if hits else float("nan")


def restore_metrics(
    clean_x: np.ndarray,
    clean_a: np.ndarray,
    cand_x: np.ndarray,
    cand_a: np.ndarray,
    *,
    biased_x: np.ndarray | None = None,
    biased_a: np.ndarray | None = None,
    nn_k: int = 10,
    nn_queries: int = 512,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute G1–G4 for a candidate restore; optionally vs biased baseline.

    G1: mean user score-corr(cand, clean)
    G2: alias of G1 (signal kept on restored scores) — same number; baseline uses biased
    G3: Procrustes MSE users / items
    G4: NN consistency users / items
    """
    cx, ca = _as2d(clean_x), _as2d(clean_a)
    xx, aa = _as2d(cand_x), _as2d(cand_a)
    s_clean = pairwise_scores(cx, ca)
    s_cand = pairwise_scores(xx, aa)
    g1 = mean_user_score_corr(s_cand, s_clean)
    out: dict[str, Any] = {
        "G1_score_corr": g1,
        "G2_signal_kept": g1,
        "G3_procrustes_mse_users": procrustes_mse(xx, cx)[0],
        "G3_procrustes_mse_items": procrustes_mse(aa, ca)[0],
        "G4_nn_users": nn_consistency(xx, cx, k=nn_k, n_query=nn_queries, seed=seed),
        "G4_nn_items": nn_consistency(aa, ca, k=nn_k, n_query=nn_queries, seed=seed + 1),
    }
    if biased_x is not None and biased_a is not None:
        bx, ba = _as2d(biased_x), _as2d(biased_a)
        s_b = pairwise_scores(bx, ba)
        out["baseline_G1_score_corr"] = mean_user_score_corr(s_b, s_clean)
        out["baseline_G3_mse_users"] = procrustes_mse(bx, cx)[0]
        out["baseline_G3_mse_items"] = procrustes_mse(ba, ca)[0]
        out["baseline_G4_nn_users"] = nn_consistency(bx, cx, k=nn_k, n_query=nn_queries, seed=seed)
        out["baseline_G4_nn_items"] = nn_consistency(ba, ca, k=nn_k, n_query=nn_queries, seed=seed + 1)
        out["delta_G1_vs_biased"] = float(out["G1_score_corr"] - out["baseline_G1_score_corr"])
    return out
