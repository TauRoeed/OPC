"""DM restore on a synthetic warp world; no negative mining."""
from __future__ import annotations

import numpy as np
import torch

from training.embedding_restore_dmdr import fit_policy_restore, fit_qhat_score
from utils.embedding_restore_metrics import restore_metrics


def test_dm_restore_lifts_g1_when_qhat_is_clean():
    rng = np.random.default_rng(2)
    n_u, n_a, d = 40, 30, 6
    cx = rng.normal(size=(n_u, d)).astype(np.float32)
    ca = rng.normal(size=(n_a, d)).astype(np.float32)
    W = (rng.normal(size=(d, d)) * 0.4 + np.eye(d) * 1.15).astype(np.float32)
    bx, ba = (cx @ W).astype(np.float32), (ca @ W).astype(np.float32)
    # teacher q from clean scores, as a stand-in for a well-specified DM reward model
    clean = cx @ ca.T
    q = 1.0 / (1.0 + np.exp(-np.clip(1.8 * clean - 0.3, -20, 20)))
    n = 4000
    users = rng.integers(0, n_u, size=n)
    # logger-like: sample from biased softmax
    actions = np.empty(n, dtype=np.int64)
    pscores = np.empty(n, dtype=np.float32)
    for i, u in enumerate(users):
        logits = bx[u] @ ba.T
        p = np.exp(logits - logits.max())
        p /= p.sum()
        actions[i] = int(rng.choice(n_a, p=p))
        pscores[i] = float(p[actions[i]])
    rewards = (rng.random(n) < q[users, actions]).astype(np.float32)
    q_rows = torch.as_tensor(q, dtype=torch.float32)
    model = fit_policy_restore(
        bx, ba, users, actions, rewards, pscores, q_rows,
        objective="dm", temperature=1.0, steps=400, batch_size=128, lr=5e-3, seed=2, device="cpu",
    )
    rx, ra = model.materialize(bx, ba, torch.device("cpu"))
    m = restore_metrics(cx, ca, rx, ra, biased_x=bx, biased_a=ba, nn_queries=24, nn_k=5)
    assert m["G1_score_corr"] > m["baseline_G1_score_corr"] + 0.03


def test_dr_restore_runs_without_sampled_negatives():
    rng = np.random.default_rng(3)
    n_u, n_a, d = 16, 12, 4
    bx = rng.normal(size=(n_u, d)).astype(np.float32)
    ba = rng.normal(size=(n_a, d)).astype(np.float32)
    n = 200
    users = rng.integers(0, n_u, size=n)
    actions = rng.integers(0, n_a, size=n)
    rewards = rng.integers(0, 2, size=n).astype(np.float32)
    pscores = np.full(n, 1.0 / n_a, dtype=np.float32)
    q = torch.sigmoid(torch.as_tensor(bx @ ba.T, dtype=torch.float32))
    model = fit_policy_restore(
        bx, ba, users, actions, rewards, pscores, q,
        objective="dr", temperature=1.0, steps=20, batch_size=32, lr=1e-3, seed=3, device="cpu",
    )
    rx, ra = model.materialize(bx, ba, torch.device("cpu"))
    assert np.isfinite(rx).all() and np.isfinite(ra).all()
    assert rx.shape == bx.shape and ra.shape == ba.shape


def test_score_qhat_is_monotone_in_biased_logger_scores():
    rng = np.random.default_rng(4)
    n_u, n_a, d = 12, 10, 4
    bx = rng.normal(size=(n_u, d)).astype(np.float32)
    ba = rng.normal(size=(n_a, d)).astype(np.float32)
    n = 800
    users = rng.integers(0, n_u, size=n)
    actions = rng.integers(0, n_a, size=n)
    scores = (bx[users] * ba[actions]).sum(axis=1)
    p = 1.0 / (1.0 + np.exp(-(1.4 * scores - 0.2)))
    rewards = (rng.random(n) < p).astype(np.float32)
    rows = {"x_idx": users, "a": actions, "r": rewards}
    q = fit_qhat_score(bx, ba, rows, torch.device("cpu")).numpy()
    biased = bx @ ba.T
    assert np.all(np.argsort(q, axis=1) == np.argsort(biased, axis=1))
