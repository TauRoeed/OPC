"""Phase 2 checks: logged affine restore on a synthetic warp world."""
from __future__ import annotations

import numpy as np
import torch

from training.embedding_restore_logged import (
    _fit_scale_offset,
    _ips_weights,
    d1_linear_q,
    fit_logged_restore,
)
from utils.embedding_restore_metrics import pairwise_scores, restore_metrics


def test_ips_weights_mean_one():
    p = np.array([0.5, 0.1, 0.01, 0.001], dtype=np.float64)
    w = _ips_weights(p, clip=20.0)
    assert abs(float(w.mean()) - 1.0) < 1e-5
    assert np.all(w > 0)


def test_d1_calibrated_scores_fit_holdout():
    rng = np.random.default_rng(0)
    s = rng.normal(size=4000)
    p = 1.0 / (1.0 + np.exp(-(1.7 * s - 0.4)))
    y = (rng.random(len(s)) < p).astype(np.float64)
    d1 = d1_linear_q(s[:3000], y[:3000], s[3000:], y[3000:])
    assert d1["holdout_bce"] < 0.7
    assert d1["holdout_bce"] > 0.2
    assert abs(d1["scale"] - 1.7) < 0.4
    assert abs(d1["offset"] + 0.4) < 0.4


def test_uniform_logged_nll_lifts_g1_on_warp():
    rng = np.random.default_rng(1)
    n_u, n_a, d = 80, 60, 8
    cx = rng.normal(size=(n_u, d)).astype(np.float32)
    ca = rng.normal(size=(n_a, d)).astype(np.float32)
    W = (rng.normal(size=(d, d)) * 0.45 + np.eye(d) * 1.1).astype(np.float32)
    bx, ba = (cx @ W).astype(np.float32), (ca @ W).astype(np.float32)
    n = 12_000
    users = rng.integers(0, n_u, size=n)
    actions = rng.integers(0, n_a, size=n)
    clean = (cx[users] * ca[actions]).sum(axis=1)
    # clicks follow clean scores
    logit = 2.0 * clean - 0.2
    q = 1.0 / (1.0 + np.exp(-np.clip(logit, -20, 20)))
    rewards = (rng.random(n) < q).astype(np.float32)
    pscores = np.full(n, 1.0 / n_a, dtype=np.float32)

    device = "cpu"
    model = fit_logged_restore(
        bx, ba, users, actions, rewards, pscores,
        objective="nll", steps=800, batch_size=512, lr=5e-3, seed=1,
        scale0=2.0, offset0=-0.2, device=device,
    )
    rx, ra = model.materialize(bx, ba, torch.device(device))
    m = restore_metrics(cx, ca, rx, ra, biased_x=bx, biased_a=ba, nn_queries=40, nn_k=5)
    assert m["G1_score_corr"] > m["baseline_G1_score_corr"] + 0.05
    # restore should also help a linear click model on holdout pairs
    s_b = pairwise_scores(bx, ba)
    s_r = pairwise_scores(rx, ra)
    hold_u, hold_a = rng.integers(0, n_u, size=2000), rng.integers(0, n_a, size=2000)
    hold_clean = (cx[hold_u] * ca[hold_a]).sum(axis=1)
    hold_q = 1.0 / (1.0 + np.exp(-np.clip(2.0 * hold_clean - 0.2, -20, 20)))
    hold_y = (rng.random(2000) < hold_q).astype(np.float64)
    bce_b = d1_linear_q(
        s_b[users, actions], rewards, s_b[hold_u, hold_a], hold_y
    )["holdout_bce"]
    bce_r = d1_linear_q(
        s_r[users, actions], rewards, s_r[hold_u, hold_a], hold_y
    )["holdout_bce"]
    assert bce_r < bce_b
    _ = _fit_scale_offset  # imported for the helper smoke path
