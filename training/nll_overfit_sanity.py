"""Tiny-batch NLL overfit sanity (capacity rule of thumb).

Classic DL check: take a *small* set of logged (u, a, y) rows and ask whether
``LoggedNLL`` / click-logit BCE can drive **train** NLL far below the Bernoulli
entropy floor ``H(ȳ)``. If a class cannot memorize a tiny batch, failures on the
full study are not cleanly attributable to misspecification / generalization.

Used by ``tests/test_nll_tiny_batch_overfit.py`` and the misspec probe script.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from models.models import CFModel, make_policy_transform
from utils.seeding import seed_everything


def bernoulli_entropy(p: float) -> float:
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return float(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)))


def logged_click_logits(model: CFModel, u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Pairwise click logits at logged (u, a) — gather-equivalent of ``click_logits``."""
    ue = model.user_embeddings(u)
    ae = model.actions_embeddings(a)
    if model.user_transform is not None:
        ue = model.user_transform(ue, u)
    if model.action_transform is not None:
        ae = model.action_transform(ae, a)
    z = (ue * ae).sum(dim=-1)
    if model.pop_weight is not None:
        z = z + model.pop_weight * model.item_popularity[a]
    scale = model._scale()
    if scale is not None:
        z = z * scale
    if model.click_bias is not None:
        z = z + model.click_bias
    return z


@dataclass(frozen=True)
class TinyBatchOverfitResult:
    policy_transform: str
    hidden: int
    n: int
    steps: int
    ybar: float
    H_ybar: float
    train_nll_final: float
    train_nll_min: float
    n_params: int

    @property
    def train_over_H(self) -> float:
        return float(self.train_nll_min / max(self.H_ybar, 1e-12))

    @property
    def memorized(self) -> bool:
        """Train NLL well below entropy floor → class can fit the tiny labels."""
        return bool(self.train_nll_min < 0.5 * self.H_ybar)


def make_tiny_logged_batch(
    *,
    n_users: int = 64,
    n_items: int = 64,
    emb_dim: int = 16,
    n: int = 64,
    seed: int = 0,
):
    """Synthetic frozen embeddings + binary labels (not from the ML world)."""
    rng = np.random.default_rng(seed)
    ux = rng.standard_normal((n_users, emb_dim)).astype(np.float32)
    ia = rng.standard_normal((n_items, emb_dim)).astype(np.float32)
    # unique-ish pairs so a flexible map can separate labels
    u = rng.integers(0, n_users, size=n).astype(np.int64)
    a = rng.integers(0, n_items, size=n).astype(np.int64)
    y = (rng.random(n) < 0.35).astype(np.float32)
    return ux, ia, u, a, y


def run_tiny_batch_nll_overfit(
    *,
    policy_transform: str = "linear+mlp",
    hidden: int = 64,
    n: int = 64,
    steps: int = 400,
    lr: float = 5e-3,
    seed: int = 0,
    device: str | torch.device = "cpu",
    n_users: int = 64,
    n_items: int = 64,
    emb_dim: int = 16,
) -> TinyBatchOverfitResult:
    """Adam on logged BCE for ``steps``; report min/final train NLL on that batch only."""
    device = torch.device(device)
    seed_everything(int(seed))
    ux, ia, u, a, y = make_tiny_logged_batch(
        n_users=n_users, n_items=n_items, emb_dim=emb_dim, n=n, seed=seed
    )
    ybar = float(y.mean())
    click_b0 = float(np.log(np.clip(ybar, 1e-4, 1 - 1e-4) / (1 - np.clip(ybar, 1e-4, 1 - 1e-4))))

    model = CFModel(
        n_users,
        n_items,
        emb_dim,
        initial_user_embeddings=torch.as_tensor(ux, device=device),
        initial_actions_embeddings=torch.as_tensor(ia, device=device),
        user_transform=make_policy_transform(policy_transform, emb_dim, hidden=hidden),
        action_transform=make_policy_transform(policy_transform, emb_dim, hidden=hidden),
        temperature=1.0,
        logit_scale=1.0,
        learn_logit_scale=True,
        learn_click_bias=True,
        click_bias=click_b0,
    ).to(device)

    u_t = torch.as_tensor(u, device=device)
    a_t = torch.as_tensor(a, device=device)
    y_t = torch.as_tensor(y, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(lr))

    nlls = []
    for _ in range(int(steps)):
        model.train()
        z = logged_click_logits(model, u_t, a_t)
        loss = F.binary_cross_entropy_with_logits(z, y_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        nlls.append(float(loss.detach().item()))

    return TinyBatchOverfitResult(
        policy_transform=str(policy_transform),
        hidden=int(hidden),
        n=int(n),
        steps=int(steps),
        ybar=ybar,
        H_ybar=bernoulli_entropy(ybar),
        train_nll_final=float(nlls[-1]),
        train_nll_min=float(min(nlls)),
        n_params=int(sum(p.numel() for p in params)),
    )
