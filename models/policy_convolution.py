"""kNN convolution of the doubly robust correction.

The smoothed target mass at a logged action is the mean of the softmax over that
action's k nearest items (itself included):

    log π̄(a|x) = logsumexp(s_N) − log Z(x) − log(k)

log Z stays in the graph, so a non-neighbor still receives the softmax gradient.
The direct-method term is the ordinary one, sum_a π(a|x) q(a,x). At k = 1 the
correction is the standard DR correction.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from models.custom_losses import harmonic_importance_weights


def item_knn(item_emb: np.ndarray, k: int, *, device: torch.device | None = None) -> np.ndarray:
    """int64 index [n_items, k]. Column 0 is the item itself; the rest are the nearest others.

    Neighbors are cosine neighbors of the L2-normalized rows. The self column is
    written explicitly, so a tied top-k cannot drop or duplicate the item.
    """
    emb = np.asarray(item_emb, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"item_emb must be rank 2, got {emb.shape}")
    n, _ = emb.shape
    k = int(k)
    if k < 1 or k > n:
        raise ValueError(f"k must be in 1..{n}, got {k}")
    dev = device if device is not None else torch.device("cpu")
    x = torch.as_tensor(emb, device=dev, dtype=torch.float32)
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)
    # Cosine Gram. Diagonal is irrelevant: neighbors are chosen with it set to -inf.
    sim = x @ x.T
    sim.fill_diagonal_(-float("inf"))
    self_idx = torch.arange(n, device=dev, dtype=torch.int64)
    if k == 1:
        return self_idx[:, None].cpu().numpy()
    others = torch.topk(sim, k - 1, dim=1).indices.to(torch.int64)
    return torch.cat([self_idx[:, None], others], dim=1).cpu().numpy()


def shuffled_item_knn(item_emb: np.ndarray, k: int, seed: int, *, device: torch.device | None = None) -> np.ndarray:
    """kNN after giving each item a random other item's factor.

    Row a of the returned index is a neighborhood in item-id space, but the
    factors those ids were matched on have been permuted. Degree and the self
    column match ``item_knn``. Mapping the neighbors back to the original
    factors would rebuild the original graph, so the permutation is left in place.
    """
    emb = np.asarray(item_emb, dtype=np.float32)
    n = int(emb.shape[0])
    perm = np.random.default_rng(int(seed)).permutation(n)
    return item_knn(emb[perm], k, device=device)


def log_pi_bar(logits: torch.Tensor, actions: torch.Tensor, knn: torch.Tensor) -> torch.Tensor:
    """log(mean of softmax over the k neighbors), with log Z live.

    ``logits`` is [batch, catalog], ``actions`` is [batch], ``knn`` is [catalog, k]
    on the same device. k = 1 returns log softmax at the logged action.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be [batch, catalog], got {tuple(logits.shape)}")
    neigh = knn[actions.long()]
    gathered = logits.gather(1, neigh)
    log_z = torch.logsumexp(logits, dim=1)
    return torch.logsumexp(gathered, dim=1) - log_z - math.log(neigh.shape[1])


def pc_dr_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    q: torch.Tensor,
    mu_bar: torch.Tensor,
    knn: torch.Tensor,
    *,
    harmonic_lambda: float = 0.1,
) -> torch.Tensor:
    """Negative mean of DM(q, π) + harmonic(π̄ / μ̄) (r − q_a). Direct gradient, no self-normalization.

    ``q`` is [batch, catalog]. ``mu_bar`` is the frozen convolved logging probability
    at the logged action. ``harmonic_lambda`` is Metelli's λ (0.1 is the study default).
    """
    actions = actions.long()
    log_bar = log_pi_bar(logits, actions, knn)
    pi_bar = log_bar.exp()
    weight = harmonic_importance_weights(pi_bar, mu_bar, harmonic_lambda, True)
    rows = torch.arange(actions.shape[0], device=logits.device)
    q_a = q[rows, actions]
    correction = weight * (rewards - q_a)
    log_z = torch.logsumexp(logits, dim=1, keepdim=True)
    pi = (logits - log_z).exp()
    direct = (pi * q).sum(dim=1)
    return -(correction + direct).mean()


def clpi_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    pscore: torch.Tensor,
    *,
    tau: float,
) -> torch.Tensor:
    """Clipped local policy improvement: −mean[ r / max(π₀, τ) · log π(a|x) ].

    τ is prespecified (the runner uses 1/|A|). This is the weighted log-likelihood,
    not an importance-weighted value estimate.
    """
    log_pi = torch.log_softmax(logits, dim=1)
    rows = torch.arange(actions.shape[0], device=logits.device)
    coef = rewards / pscore.clamp(min=float(tau))
    return -(coef * log_pi[rows, actions.long()]).mean()


@torch.no_grad()
def logging_neighbor_mean(
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    users: np.ndarray,
    actions: np.ndarray,
    knn: np.ndarray,
    temperature: float,
    *,
    uniform_mix: float = 0.0,
    device: torch.device | None = None,
    chunk: int = 2048,
) -> np.ndarray:
    """μ̄(a_i|x_i) = mean of the logging policy over knn(a_i), in float64.

    Matches ``Policy``: softmax((u·a) / T), then the uniform mixture
    (1−α) π + α/|A|. The mixture of a mean is the mean of the mixture, and the
    uniform policy averages to 1/|A|.
    """
    dev = device if device is not None else torch.device("cpu")
    users_t = torch.as_tensor(np.asarray(users, dtype=np.int64), device=dev)
    actions_t = torch.as_tensor(np.asarray(actions, dtype=np.int64), device=dev)
    ue = torch.as_tensor(np.asarray(user_emb, dtype=np.float64), device=dev)
    ie = torch.as_tensor(np.asarray(item_emb, dtype=np.float64), device=dev)
    knn_t = torch.as_tensor(np.asarray(knn, dtype=np.int64), device=dev)
    temp = max(float(temperature), 1e-8)
    alpha = float(uniform_mix)
    n_actions = int(ie.shape[0])
    out = torch.empty(users_t.shape[0], dtype=torch.float64, device=dev)
    for s in range(0, int(users_t.shape[0]), int(chunk)):
        e = min(s + int(chunk), int(users_t.shape[0]))
        logits = (ue[users_t[s:e]] @ ie.T) / temp
        log_bar = log_pi_bar(logits, actions_t[s:e], knn_t)
        pi_bar = log_bar.exp()
        if alpha > 0.0:
            pi_bar = (1.0 - alpha) * pi_bar + alpha / n_actions
        out[s:e] = pi_bar
    return out.cpu().numpy()
