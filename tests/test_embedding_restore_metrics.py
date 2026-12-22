"""Phase 0 unit checks for embedding restore geometry metrics."""
from __future__ import annotations

import numpy as np

from utils.embedding_restore_metrics import restore_metrics


def _world(seed: int = 0, n_u: int = 60, n_a: int = 90, d: int = 6):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_u, d)), rng.normal(size=(n_a, d)), rng


def test_clean_self_check_near_perfect():
    cx, ca, _ = _world()
    m = restore_metrics(cx, ca, cx, ca, nn_queries=32, nn_k=5)
    assert m["G1_score_corr"] > 0.999
    assert m["G3_procrustes_mse_users"] < 1e-10
    assert m["G4_nn_users"] > 0.99


def test_identity_on_biased_matches_baseline():
    cx, ca, rng = _world()
    W = rng.normal(size=(cx.shape[1], cx.shape[1])) * 0.35 + np.eye(cx.shape[1])
    bx, ba = cx @ W, ca @ W
    m = restore_metrics(cx, ca, bx, ba, biased_x=bx, biased_a=ba, nn_queries=32, nn_k=5)
    assert abs(m["G1_score_corr"] - m["baseline_G1_score_corr"]) < 1e-12
    assert abs(m["delta_G1_vs_biased"]) < 1e-12


def test_oracle_inverse_beats_biased():
    cx, ca, rng = _world()
    W = rng.normal(size=(cx.shape[1], cx.shape[1])) * 0.4 + np.eye(cx.shape[1]) * 1.15
    W_inv = np.linalg.inv(W)
    bx, ba = cx @ W, ca @ W
    rx, ra = bx @ W_inv, ba @ W_inv
    m = restore_metrics(cx, ca, rx, ra, biased_x=bx, biased_a=ba, nn_queries=48, nn_k=5)
    assert m["G1_score_corr"] > m["baseline_G1_score_corr"] + 0.01
    assert m["G3_procrustes_mse_users"] < m["baseline_G3_mse_users"]
