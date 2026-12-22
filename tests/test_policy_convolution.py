"""Policy-convolution DR: k = 1 reproduces direct harmonic DR, and the log-partition stays live."""

import math

import numpy as np
import pytest
import torch

from models.custom_losses import DRPolicyLoss
from models.policy_convolution import item_knn, log_pi_bar, pc_dr_loss, shuffled_item_knn


def _world(n=32, a=20, d=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, a, generator=g, dtype=torch.float64)
    actions = torch.randint(0, a, (n,), generator=g)
    rewards = torch.randint(0, 2, (n,), generator=g, dtype=torch.float64)
    q = torch.rand(n, a, generator=g, dtype=torch.float64)
    pscore = torch.rand(n, generator=g, dtype=torch.float64) * 0.2 + 0.05
    return logits, actions, rewards, q, pscore


def test_self_is_first_and_unique():
    emb = np.random.default_rng(0).normal(size=(30, 5)).astype(np.float32)
    knn = item_knn(emb, 7)
    assert knn.shape == (30, 7)
    assert np.array_equal(knn[:, 0], np.arange(30))
    for row in knn:
        assert len(set(row.tolist())) == 7


def test_k1_loss_and_gradient_match_direct_harmonic_dr():
    logits, actions, rewards, q, pscore = _world()
    knn = torch.arange(logits.shape[1])[:, None]
    leaf = logits.clone().requires_grad_(True)
    pc = pc_dr_loss(leaf, actions, rewards, q, pscore, knn, harmonic_lambda=0.1)
    pi = torch.softmax(leaf, dim=1)
    dr = DRPolicyLoss(use_log_trick=False, weights="harmonic:0.1")
    ref = dr(pscore, q, pi, rewards, actions)
    torch.testing.assert_close(pc, ref, rtol=1e-10, atol=1e-10)
    g_pc, g_dr = torch.autograd.grad(pc, leaf, retain_graph=True)[0], torch.autograd.grad(ref, leaf)[0]
    torch.testing.assert_close(g_pc, g_dr, rtol=1e-8, atol=1e-10)


def test_log_partition_reaches_non_neighbors():
    """Detaching log Z would zero the gradient outside the neighborhood. It must not."""
    g = torch.Generator().manual_seed(1)
    n_actions, logged, neighbor = 12, 3, 4
    logits = torch.randn(1, n_actions, generator=g, dtype=torch.float64, requires_grad=True)
    full = torch.arange(n_actions)[:, None].repeat(1, 2)
    full[logged, 1] = neighbor
    full[:, 0] = torch.arange(n_actions)
    loss = pc_dr_loss(
        logits,
        torch.tensor([logged]),
        torch.tensor([1.0], dtype=torch.float64),
        torch.full((1, n_actions), 0.2, dtype=torch.float64),
        torch.tensor([0.1], dtype=torch.float64),
        full,
        harmonic_lambda=0.1,
    )
    (grad,) = torch.autograd.grad(loss, logits)
    far = 0
    assert far not in (logged, neighbor)
    assert float(grad[0, far].abs()) > 0.0
    assert float(grad[0, neighbor].abs()) > 0.0
    # The closed form: d log π̄ / d s_far = −π(far).
    with torch.no_grad():
        pi = torch.softmax(logits, dim=1)
        log_bar = log_pi_bar(logits.detach(), torch.tensor([logged]), full)
    # Finite difference on the far logit, through the whole loss, is nonzero in the same direction
    # as the autograd entry. The identity checked here is the score of log π̄ itself.
    s = logits.detach().clone().requires_grad_(True)
    (g_log,) = torch.autograd.grad(log_pi_bar(s, torch.tensor([logged]), full).sum(), s)
    torch.testing.assert_close(g_log[0, far], -pi[0, far], rtol=1e-8, atol=1e-10)
    assert math.isfinite(float(log_bar))


def test_shuffle_changes_neighbors_and_keeps_degree():
    emb = np.random.default_rng(2).normal(size=(25, 4)).astype(np.float32)
    base = item_knn(emb, 5)
    shuffled = shuffled_item_knn(emb, 5, seed=7)
    assert shuffled.shape == base.shape
    assert np.array_equal(shuffled[:, 0], np.arange(25))
    assert not np.array_equal(base[:, 1:], shuffled[:, 1:])


def test_rejects_bad_k():
    emb = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        item_knn(emb, 0)
    with pytest.raises(ValueError):
        item_knn(emb, 5)
