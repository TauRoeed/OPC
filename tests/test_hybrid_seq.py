"""NLL→DR sequential hybrid: epoch split + train path smoke."""
from __future__ import annotations

import numpy as np
import torch

from training.training_utils import (
    freeze_click_bias, split_hybrid_epochs, train_hybrid_seq, train_hybrid_seq_adapt,
)
from training.run_full_study import HYBRID_SEQ_METHODS, hybrid_seq_frac, hybrid_seq_is_adapt
from models.custom_losses import DRPolicyLoss, LoggedNLLPolicyLoss
from models.models import CFModel, GlobalLinearCorrection


def test_split_hybrid_epochs():
    assert split_hybrid_epochs(20, 0.25) == (5, 15)
    assert split_hybrid_epochs(20, 0.5) == (10, 10)
    assert split_hybrid_epochs(20, 0.75) == (15, 5)
    assert split_hybrid_epochs(5, 0.25) == (1, 4)
    assert split_hybrid_epochs(10, 0.0) == (0, 10)
    assert split_hybrid_epochs(10, 1.0) == (10, 0)


def test_hybrid_seq_frac_parse():
    assert hybrid_seq_frac("hybrid_seq_f0.25") == 0.25
    assert hybrid_seq_frac("hybrid_seq_f0.5") == 0.5
    assert hybrid_seq_frac("hybrid_seq_f0.75") == 0.75
    assert hybrid_seq_frac("nll") is None
    assert hybrid_seq_frac("hybrid_seq_adapt") is None
    assert hybrid_seq_is_adapt("hybrid_seq_adapt")
    assert not hybrid_seq_is_adapt("hybrid_seq_f0.5")
    assert set(HYBRID_SEQ_METHODS) == {
        "hybrid_seq_f0.25", "hybrid_seq_f0.5", "hybrid_seq_f0.75", "hybrid_seq_adapt",
    }


def test_freeze_click_bias():
    n_u, n_a, d = 8, 6, 4
    model = CFModel(
        n_u, n_a, d,
        initial_user_embeddings=torch.randn(n_u, d),
        initial_actions_embeddings=torch.randn(n_a, d),
        user_transform=GlobalLinearCorrection(d),
        action_transform=GlobalLinearCorrection(d),
        learn_logit_scale=True,
        learn_click_bias=True,
        click_bias=0.1,
    )
    assert model.click_bias.requires_grad
    freeze_click_bias(model)
    assert not model.click_bias.requires_grad


def test_train_hybrid_seq_smoke():
    """One tiny epoch each phase; loss finite and bias frozen after NLL."""
    torch.manual_seed(0)
    n_u, n_a, d, n = 16, 10, 4, 32
    model = CFModel(
        n_u, n_a, d,
        initial_user_embeddings=torch.randn(n_u, d),
        initial_actions_embeddings=torch.randn(n_a, d),
        user_transform=GlobalLinearCorrection(d),
        action_transform=GlobalLinearCorrection(d),
        learn_logit_scale=True,
        learn_click_bias=True,
        click_bias=0.0,
    )
    users = torch.randint(0, n_u, (n,))
    actions = torch.randint(0, n_a, (n,))
    rewards = torch.randint(0, 2, (n,)).float()
    pscore = torch.full((n,), 1.0 / n_a)

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return users[i], actions[i], rewards[i], pscore[i]

    loader = torch.utils.data.DataLoader(_DS(), batch_size=8, shuffle=False)
    scores = torch.randn(n_u, n_a)
    train_hybrid_seq(
        model, loader, scores,
        criterion_nll=LoggedNLLPolicyLoss(use_log_trick=False),
        criterion_dr=DRPolicyLoss(use_log_trick=False, weights="none"),
        num_epochs=2, nll_frac=0.5, lr=1e-3, device="cpu",
    )
    assert not model.click_bias.requires_grad
    # forward still works
    with torch.no_grad():
        p = model(users[:4])
        assert torch.isfinite(p).all()


def test_train_hybrid_seq_adapt_respects_bounds_and_freezes_bias():
    torch.manual_seed(1)
    n_u, n_a, d, n = 16, 10, 4, 32
    model = CFModel(
        n_u, n_a, d,
        initial_user_embeddings=torch.randn(n_u, d),
        initial_actions_embeddings=torch.randn(n_a, d),
        user_transform=GlobalLinearCorrection(d),
        action_transform=GlobalLinearCorrection(d),
        learn_logit_scale=True,
        learn_click_bias=True,
        click_bias=0.0,
    )
    users = torch.randint(0, n_u, (n,))
    actions = torch.randint(0, n_a, (n,))
    rewards = torch.randint(0, 2, (n,)).float()
    pscore = torch.full((n,), 1.0 / n_a)

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return users[i], actions[i], rewards[i], pscore[i]

    loader = torch.utils.data.DataLoader(_DS(), batch_size=8, shuffle=False)
    scores = torch.randn(n_u, n_a)
    calls = {"n": 0}

    def val_fn():
        calls["n"] += 1
        # Always "improving" → hit f_max (0.75 of 8 = 6)
        return 1.0 / (calls["n"] + 1)

    _, realized = train_hybrid_seq_adapt(
        model, loader, scores,
        criterion_nll=LoggedNLLPolicyLoss(use_log_trick=False),
        criterion_dr=DRPolicyLoss(use_log_trick=False, weights="none"),
        val_nll_fn=val_fn,
        num_epochs=8, patience=2, f_min=0.25, f_max=0.75, lr=1e-3, device="cpu",
    )
    assert not model.click_bias.requires_grad
    assert abs(realized - 0.75) < 1e-9
    assert calls["n"] == 6

    # Flat val-NLL: epoch 1 sets best; then patience non-improving epochs → switch at
    # max(min_a, 1+patience)/E = 3/8 when min_a=2, patience=2.
    model2 = CFModel(
        n_u, n_a, d,
        initial_user_embeddings=torch.randn(n_u, d),
        initial_actions_embeddings=torch.randn(n_a, d),
        user_transform=GlobalLinearCorrection(d),
        action_transform=GlobalLinearCorrection(d),
        learn_logit_scale=True,
        learn_click_bias=True,
        click_bias=0.0,
    )
    _, realized2 = train_hybrid_seq_adapt(
        model2, loader, scores,
        criterion_nll=LoggedNLLPolicyLoss(use_log_trick=False),
        criterion_dr=DRPolicyLoss(use_log_trick=False, weights="none"),
        val_nll_fn=lambda: 1.0,
        num_epochs=8, patience=2, f_min=0.25, f_max=0.75, lr=1e-3, device="cpu",
    )
    assert abs(realized2 - 0.375) < 1e-9
    assert not model2.click_bias.requires_grad
