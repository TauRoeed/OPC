
import warnings
warnings.filterwarnings("ignore")
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.utils import check_random_state
# from memory_profiler import profile

from scipy.special import expit, softmax
from abc import ABCMeta


"""Regression Model Class for Estimating Mean Reward Functions."""
from dataclasses import dataclass, field
from typing import Optional

from sklearn.base import BaseEstimator, ClassifierMixin, clone, is_classifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.utils import check_random_state
from sklearn.utils import check_scalar

from utils.saito_helpers import check_bandit_feedback_inputs

# RegressionModel feature maps: ``concat`` = [x, a]; ``interaction`` = [x, a, x * a]
# (x * a lets a linear model express user-specific item preferences).
REWARD_FEATURES = ("concat", "interaction")


class _ConstantBinaryProbaClassifier(ClassifierMixin, BaseEstimator):
    """When training labels are a single class, ``LogisticRegression`` cannot fit; this mirrors ``predict_proba[:, 1]``."""

    def __init__(self, p_positive: float = 0.5):
        self.p_positive = float(p_positive)

    def fit(self, X, y=None, sample_weight=None):
        return self

    def predict_proba(self, X):
        n = X.shape[0]
        p = float(np.clip(self.p_positive, 1e-8, 1.0 - 1e-8))
        return np.column_stack(
            [np.full(n, 1.0 - p, dtype=np.float64), np.full(n, p, dtype=np.float64)]
        )

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _fit_classifier_handling_single_class(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> BaseEstimator:
    y = np.asarray(y, dtype=np.float64).ravel()
    if is_classifier(estimator) and len(np.unique(y)) < 2:
        p = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        return _ConstantBinaryProbaClassifier(p_positive=p).fit(X, y)
    if sample_weight is None:
        estimator.fit(X, y)
    else:
        estimator.fit(X, y, sample_weight=sample_weight)
    return estimator


class NeighborhoodModel(metaclass=ABCMeta):
    def __init__(self, context, actions, action_emb, context_emb, rewards, num_neighbors=5, chunksize=3000, gamma=0.5):
        self.gamma = gamma
        self.num_neighbors = num_neighbors
        self.chunksize = chunksize
        self.fit(action_emb, context_emb, actions, context, rewards)


    def fit(self, action_emb, context_emb, actions, context, rewards):
        self.update(action_emb, context_emb, calc=False)
        self.actions = np.int32(actions)
        self.context = np.int32(context)
        self.reward = np.float32(rewards)
        self.calculate_scores()


    def update(self, action_emb, context_emb, calc=True):
        action_emb = np.divide(action_emb.T, np.linalg.norm(action_emb, axis=1))
        self.action_similarity = (action_emb.T @ action_emb + 1) / 2
        
        context_emb = np.divide(context_emb.T, np.linalg.norm(context_emb, axis=1))
        self.context_similarity = (context_emb.T @ context_emb + 1) / 2
        if calc:
            self.calculate_scores()


    def add_data(self, context, actions, rewards):
        self.actions = np.concatenate(self.actions, actions)
        self.context = np.concatenate(self.context, context)
        self.reward = np.concatenate(self.reward, rewards)
        self.calculate_scores()
    

    def calculate_scores(self):
        context = np.arange(self.context_similarity.shape[0])
        self.scores = self.context_convolve(context)


    def convolve(self, test_actions, test_context):
        # Preallocate output
        B = test_context.shape[0]
        weighted_sum = np.zeros(B, dtype=np.float16)
        sim_sum = np.zeros(B, dtype=np.float16)

        for chunk_start in range(0, B, self.chunksize):
            chunk_end = min(chunk_start + self.chunksize, B)

            cosine_context = self.context_similarity[np.int32(test_context[chunk_start:chunk_end])][:, self.context]
            cosine_actions = self.action_similarity[np.int32(test_actions[chunk_start:chunk_end])][:, self.actions]
            tot_cosine = self.gamma * cosine_actions + (1 - self.gamma) * cosine_context

            del cosine_context, cosine_actions

            chunk_top_k_idx = np.argpartition(tot_cosine, -self.num_neighbors, axis=1)[:, -self.num_neighbors:]

            # Get similarity and rewards for each example in the chunk
            similarity = tot_cosine[np.arange(chunk_end - chunk_start)[:, None], chunk_top_k_idx]
            r_chunk = self.reward[chunk_top_k_idx]

            weighted_sum[chunk_start:chunk_end] = (similarity * r_chunk).sum(axis=1)
            sim_sum[chunk_start:chunk_end] = similarity.sum(axis=1)

        return weighted_sum / (sim_sum + 1e-8)
    

    def context_convolve(self, test_context):
        all_context = test_context.reshape(-1, 1) @ np.ones((1, self.action_similarity.shape[0]))
        all_context = all_context.flatten()

        all_actions = np.arange(self.action_similarity.shape[0]).reshape(-1, 1) @ np.ones((1, test_context.shape[0]))
        all_actions = all_actions.T.flatten()

        eta_all = self.convolve(all_actions, all_context)
        eta_all = eta_all.reshape(test_context.shape[0], self.action_similarity.shape[0], 1)
        return eta_all
    

    def predict(self, test_context):       
        return self.scores[np.int32(test_context)]


class PairMLPScorer(nn.Module):
    """
    Non-linear scorer for (user, item) embedding pairs.
    """
    def __init__(
        self,
        embedding_dim: int,
        hidden_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        h = hidden_mult * embedding_dim

        self.net = nn.Sequential(
            nn.Linear(3 * embedding_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, 1),
        )

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        u: (B, d)
        v: (B, d)

        returns: (B,) scores
        """
        x = torch.cat([u, v, u * v], dim=-1)
        return self.net(x).squeeze(-1)


class SingleMLPTransform(nn.Module):
    """
    Shape-preserving non-linear embedding transform.

    y = x + MLP(LN(x))

    Works for users or items.
    """
    def __init__(
        self,
        embedding_dim: int,
        hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ln = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, idx=None):
        """
        x: (..., d)
        returns: (..., d)
        """        
        return x + self.mlp(self.ln(x))


class GlobalLinearCorrection(nn.Module):
    """y = x + D x + b = (I + D) x + b: one linear map shared by every user (or every item).

    D and b start at 0, so the corrected vectors, and the policy, start exactly at the logger's
    (x + 0 is exact even under TF32, unlike I @ x).
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(embedding_dim, embedding_dim))
        self.bias = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x: torch.Tensor, idx=None):
        return x + F.linear(x, self.delta, self.bias)


class LinearPlusMLPCorrection(nn.Module):
    """``GlobalLinearCorrection`` plus an MLP term whose last layer starts at zero:
    y = (I + D) x + b + MLP(x), exactly x at the start.

    The MLP sees the raw vector: no LayerNorm (it would hide each vector's norm and its component
    along (1, ..., 1)) and no dropout (random masks that also differ between CPU and GPU).
    """

    def __init__(self, embedding_dim: int, hidden: int = 64):
        super().__init__()
        self.linear = GlobalLinearCorrection(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embedding_dim),
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor, idx=None):
        return self.linear(x) + self.mlp(x)


# --policy-transform: how the learned policy corrects the biased vectors (one module for users,
# one for items). linear = GlobalLinearCorrection (default), mlp = SingleMLPTransform (x + MLP(LN(x)),
# random init, dropout; the older transform), linear+mlp = (I + D) x + b + MLP(x), starting at the
# identity, without LayerNorm or dropout. blob = BlobClassCFModel (not a per-side transform): free
# bilinear M plus per-item κ on frozen logger vectors (BLOB's score class under OPC DR / NLL).
POLICY_TRANSFORMS = ("linear", "linear+mlp", "mlp", "blob")
VECTOR_TRANSFORMS = ("linear", "linear+mlp", "mlp")  # per-side modules from make_policy_transform
LOGIT_SCALE_SPEED = 30.0  # log s = LOGIT_SCALE_SPEED * theta: Adam moves theta by ~lr per step


def make_policy_transform(kind: str, embedding_dim: int, hidden: int = 64) -> nn.Module:
    kind = str(kind).lower()
    if kind == "blob":
        raise ValueError(
            "policy_transform='blob' is BlobClassCFModel (xᵀMa+κ), not a per-side vector transform; "
            "build it via BlobClassCFModel / the trainer's blob branch"
        )
    hidden = int(hidden)
    if hidden < 1:
        raise ValueError(f"MLP hidden width must be >= 1, got {hidden}")
    if kind == "linear":
        return GlobalLinearCorrection(embedding_dim)
    if kind == "linear+mlp":
        return LinearPlusMLPCorrection(embedding_dim, hidden=hidden)
    if kind == "mlp":
        return SingleMLPTransform(embedding_dim, hidden=hidden)
    raise ValueError(f"policy transform must be one of {POLICY_TRANSFORMS}, got {kind!r}")


class BlobClassCFModel(nn.Module):
    """BLOB score class on frozen logger vectors: f(u, a) = s · (xᵀ M a + κ_a) [+ b].

    Ranking / policy uses softmax(s · (xᵀ M a + κ_a) / T); optional scalar click bias b is only
    in ``click_logits`` (NLL). M starts at I and κ at 0, so the policy starts at the logger.
    ``get_params`` exports ranking vectors [x M, 1] and [a, κ] whose dot product is the score
    (same construction as ``ScoreClass`` with cls='blob' in training/class_oracles.py).
    """

    def __init__(
        self,
        num_users,
        num_actions,
        embedding_dim,
        initial_user_embeddings=None,
        initial_actions_embeddings=None,
        temperature=1.0,
        eps_greedy=0.0,
        logit_scale=1.0,
        learn_logit_scale=False,
        learn_click_bias=False,
        click_bias=0.0,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.eps_greedy = float(eps_greedy)
        if not (np.isfinite(float(logit_scale)) and float(logit_scale) > 0.0):
            raise ValueError(f"logit_scale must be > 0, got {logit_scale}")
        self.logit_scale_fixed = float(logit_scale)
        if learn_logit_scale:
            theta = float(np.log(self.logit_scale_fixed)) / LOGIT_SCALE_SPEED
            self.log_logit_scale = nn.Parameter(torch.tensor(theta, dtype=torch.float32))
        else:
            self.register_parameter("log_logit_scale", None)
        if learn_click_bias:
            self.click_bias = nn.Parameter(torch.tensor(float(click_bias), dtype=torch.float32))
        else:
            self.register_parameter("click_bias", None)

        self.register_buffer("actions", torch.arange(num_actions), persistent=False)
        self.register_buffer("users", torch.arange(num_users), persistent=False)

        if initial_user_embeddings is None:
            x = torch.randn(num_users, embedding_dim)
        else:
            x = torch.as_tensor(initial_user_embeddings, dtype=torch.float32).detach().clone()
        if initial_actions_embeddings is None:
            a = torch.randn(num_actions, embedding_dim)
        else:
            a = torch.as_tensor(initial_actions_embeddings, dtype=torch.float32).detach().clone()
        if x.shape != (num_users, embedding_dim) or a.shape != (num_actions, embedding_dim):
            raise ValueError(
                f"blob embeddings must be ({num_users}, {embedding_dim}) and "
                f"({num_actions}, {embedding_dim}); got {tuple(x.shape)} and {tuple(a.shape)}"
            )
        self.register_buffer("x", x)
        self.register_buffer("a", a)
        self.M = nn.Parameter(torch.eye(embedding_dim, dtype=torch.float32))
        self.kappa = nn.Parameter(torch.zeros(num_actions, dtype=torch.float32))

    def _scale(self):
        if self.log_logit_scale is not None:
            return torch.exp(LOGIT_SCALE_SPEED * self.log_logit_scale)
        return None if self.logit_scale_fixed == 1.0 else self.logit_scale_fixed

    @property
    def logit_scale(self) -> float:
        s = self._scale()
        return 1.0 if s is None else float(s.detach() if isinstance(s, torch.Tensor) else s)

    def _raw_scores(self, user_ids):
        """xᵀ M a + κ before logit scale / click bias."""
        xu = self.x[user_ids.long()]
        return (xu @ self.M) @ self.a.T + self.kappa

    def _dot_scores(self, user_ids):
        logits = self._raw_scores(user_ids)
        scale = self._scale()
        if scale is not None:
            logits = logits * scale
        return logits

    def click_logits(self, user_ids):
        z = self._dot_scores(user_ids)
        if self.click_bias is not None:
            z = z + self.click_bias
        return z

    def forward(self, user_ids):
        logits = self._dot_scores(user_ids) / max(self.temperature, 1e-8)
        prob = F.softmax(logits, dim=1)
        if self.eps_greedy > 0.0:
            prob = (1.0 - self.eps_greedy) * prob + (self.eps_greedy / prob.shape[1])
        return prob.unsqueeze(-1)

    def get_params(self):
        """Ranking vectors [x M, 1] and [a, κ]; optional logit scale folded into users."""
        was_training = self.training
        self.eval()
        try:
            emb_x = torch.cat([self.x @ self.M, self.x.new_ones(self.x.shape[0], 1)], dim=1)
            emb_a = torch.cat([self.a, self.kappa.unsqueeze(1)], dim=1)
            scale = self._scale()
            if scale is not None:
                emb_x = emb_x * scale
            return emb_x, emb_a
        finally:
            self.train(was_training)

    def clone(self):
        return BlobClassCFModel(
            num_users=int(self.users.numel()),
            num_actions=int(self.actions.numel()),
            embedding_dim=int(self.x.shape[1]),
            initial_user_embeddings=self.x.detach().clone(),
            initial_actions_embeddings=self.a.detach().clone(),
            temperature=self.temperature,
            eps_greedy=self.eps_greedy,
            logit_scale=self.logit_scale,
            learn_logit_scale=self.log_logit_scale is not None,
            learn_click_bias=self.click_bias is not None,
            click_bias=0.0 if self.click_bias is None else float(self.click_bias.detach()),
        )


class LinearTransform(nn.Module):
    def __init__(self, embedding_size, embedding_dim):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros((embedding_size, embedding_dim)))

    def forward(self, x, idx=None):
        if idx is None:
            return x + self.delta
        else:   
            return x + self.delta[idx.long()]

    def to(self, device):
        # Move the module itself
        super().to(device)
        self.delta = self.delta.to(device)
        return self


class CFModel(nn.Module):
    """softmax(s · (u·a + w·b) / temperature) over all items.

    ``item_popularity`` (optional): BPR's item bias b, fixed; ``pop_weight`` is the starting value
    of its learnable weight w. ``get_params`` then returns the vectors with the popularity column
    (users [u, 1], items [a, w·b]) that ``Policy`` and the simulator score by dot product.

    ``logit_scale`` s (default 1: no scaling, the older model exactly) sharpens (s > 1) or flattens
    the policy without changing its ranking; ``learn_logit_scale`` learns it as
    log s = ``LOGIT_SCALE_SPEED`` · theta (theta starts at log ``logit_scale`` / speed). Adam moves
    every parameter by about lr per step, so one scalar can move this much faster than the vector
    transforms and still reach a several-fold sharpening within the searched lr × steps.
    ``get_params`` folds s into the user vectors (popularity column included), so the exported
    vectors score s · (u·a + w·b).
    """

    def __init__(
        self,
        num_users,
        num_actions,
        embedding_dim,
        initial_user_embeddings=None,
        initial_actions_embeddings=None,
        user_transform=None,
        action_transform=None,
        temperature=1.0,
        eps_greedy=0.0,
        item_popularity=None,
        pop_weight=0.0,
        logit_scale=1.0,
        learn_logit_scale=False,
        learn_click_bias=False,
        click_bias=0.0,
    ):
        super().__init__()

        self.user_transform = user_transform
        self.action_transform = action_transform
        self.temperature = float(temperature)
        self.eps_greedy = float(eps_greedy)
        if not (np.isfinite(float(logit_scale)) and float(logit_scale) > 0.0):
            raise ValueError(f"logit_scale must be > 0, got {logit_scale}")
        self.logit_scale_fixed = float(logit_scale)
        if learn_logit_scale:
            theta = float(np.log(self.logit_scale_fixed)) / LOGIT_SCALE_SPEED
            self.log_logit_scale = nn.Parameter(torch.tensor(theta, dtype=torch.float32))
        else:
            self.register_parameter("log_logit_scale", None)
        if learn_click_bias:
            self.click_bias = nn.Parameter(torch.tensor(float(click_bias), dtype=torch.float32))
        else:
            self.register_parameter("click_bias", None)

        self.register_buffer("actions", torch.arange(num_actions), persistent=False)
        self.register_buffer("users", torch.arange(num_users), persistent=False)

        if initial_user_embeddings is None:
            self.user_embeddings = nn.Embedding(num_users, embedding_dim)
        else:
            self.user_embeddings = nn.Embedding.from_pretrained(
                initial_user_embeddings, freeze=False
            )

        if initial_actions_embeddings is None:
            self.actions_embeddings = nn.Embedding(num_actions, embedding_dim)
        else:
            self.actions_embeddings = nn.Embedding.from_pretrained(
                initial_actions_embeddings, freeze=False
            )

        if user_transform is not None:
            for param in self.user_embeddings.parameters():
                param.requires_grad = False
        if action_transform is not None:
            for param in self.actions_embeddings.parameters():
                param.requires_grad = False

        if item_popularity is None:
            self.register_buffer("item_popularity", None, persistent=False)
            self.register_parameter("pop_weight", None)
        else:
            if isinstance(item_popularity, torch.Tensor):
                b = item_popularity.detach().to(torch.float32).reshape(-1).clone()
            else:
                b = torch.as_tensor(np.asarray(item_popularity, dtype=np.float32).reshape(-1))
            if b.shape[0] != num_actions:
                raise ValueError(f"item_popularity has {b.shape[0]} entries for {num_actions} actions")
            self.register_buffer("item_popularity", b, persistent=False)
            self.pop_weight = nn.Parameter(torch.tensor(float(pop_weight), dtype=torch.float32, device=b.device))

    def get_params(self):
        """Transformed embeddings with dropout/BN disabled (eval mode); with a popularity term,
        users [u, 1] and items [a, w·b]."""
        was_training = self.training
        self.eval()
        try:
            if self.user_transform is None:
                emb_x = self.user_embeddings.weight
            else:
                emb_x = self.user_transform(self.user_embeddings.weight)
            if self.action_transform is None:
                emb_a = self.actions_embeddings.weight
            else:
                emb_a = self.action_transform(self.actions_embeddings.weight)
            if self.pop_weight is not None:
                emb_x = torch.cat([emb_x, emb_x.new_ones(emb_x.shape[0], 1)], dim=1)
                emb_a = torch.cat([emb_a, (self.pop_weight * self.item_popularity).unsqueeze(1)], dim=1)
            scale = self._scale()
            if scale is not None:
                emb_x = emb_x * scale
            return emb_x, emb_a
        finally:
            self.train(was_training)

    def _scale(self):
        """The logit scale as a tensor or float, or None when it is exactly 1 and fixed."""
        if self.log_logit_scale is not None:
            return torch.exp(LOGIT_SCALE_SPEED * self.log_logit_scale)
        return None if self.logit_scale_fixed == 1.0 else self.logit_scale_fixed

    @property
    def logit_scale(self) -> float:
        s = self._scale()
        return 1.0 if s is None else float(s.detach() if isinstance(s, torch.Tensor) else s)

    def _dot_scores(self, user_ids):
        """s · (u·a [+ w·b]) before the policy temperature (click-logit scale, not softmax)."""
        user_embedding = self.user_embeddings(user_ids)
        actions_embedding = self.actions_embeddings(self.actions)
        if self.user_transform is not None:
            user_embedding = self.user_transform(user_embedding, user_ids)
        if self.action_transform is not None:
            actions_embedding = self.action_transform(actions_embedding, self.actions)
        logits = user_embedding @ actions_embedding.T
        if self.pop_weight is not None:
            logits = logits + self.pop_weight * self.item_popularity
        scale = self._scale()
        if scale is not None:
            logits = logits * scale
        return logits

    def click_logits(self, user_ids):
        """Bernoulli click logits: s·(u·a) + click_bias (no policy temperature)."""
        z = self._dot_scores(user_ids)
        if self.click_bias is not None:
            z = z + self.click_bias
        return z

    def forward(self, user_ids):
        # Match eval Policy: softmax((u·a + w·b) / temperature); optional eps-greedy floor.
        logits = self._dot_scores(user_ids) / max(self.temperature, 1e-8)
        prob = F.softmax(logits, dim=1)
        if self.eps_greedy > 0.0:
            prob = (1.0 - self.eps_greedy) * prob + (self.eps_greedy / prob.shape[1])
        return prob.unsqueeze(-1)

    def to(self, device):
        super().to(device)
        if self.user_transform is not None:
            self.user_transform = self.user_transform.to(device)
        if self.action_transform is not None:
            self.action_transform = self.action_transform.to(device)
        return self

    def clone(self):
        return CFModel(
            num_users=self.users.size(0),
            num_actions=self.actions.size(0),
            embedding_dim=self.user_embeddings.embedding_dim,
            initial_user_embeddings=self.user_embeddings.weight.data.clone(),
            initial_actions_embeddings=self.actions_embeddings.weight.data.clone(),
            user_transform=self.user_transform,
            action_transform=self.action_transform,
            temperature=self.temperature,
            eps_greedy=self.eps_greedy,
            logit_scale=self.logit_scale,
            learn_logit_scale=self.log_logit_scale is not None,
            learn_click_bias=self.click_bias is not None,
            click_bias=0.0 if self.click_bias is None else float(self.click_bias.detach()),
            **self._popularity_kwargs(),
        )

    def _popularity_kwargs(self) -> dict:
        if self.pop_weight is None:
            return {}
        return {"item_popularity": self.item_popularity, "pop_weight": float(self.pop_weight.detach())}


class LinearCFModel(nn.Module):
    def __init__(
        self,
        num_users,
        num_actions,
        embedding_dim,
        initial_user_embeddings=None,
        initial_actions_embeddings=None,
        user_transform=None,
        action_transform=None,
        temperature=1.0,
        eps_greedy=0.0,
        item_popularity=None,
        pop_weight=0.0,
    ):
        super().__init__()

        if user_transform is not None:
            self.user_transform = user_transform
        else:
            self.user_transform = LinearTransform(num_users, embedding_dim)

        if action_transform is not None:
            self.action_transform = action_transform
        else:
            self.action_transform = LinearTransform(num_actions, embedding_dim)

        self.cfmodel = CFModel(
            num_users,
            num_actions,
            embedding_dim,
            initial_user_embeddings,
            initial_actions_embeddings,
            user_transform=self.user_transform,
            action_transform=self.action_transform,
            temperature=temperature,
            eps_greedy=eps_greedy,
            item_popularity=item_popularity,
            pop_weight=pop_weight,
        )

        for param in self.cfmodel.user_embeddings.parameters():
            param.requires_grad = False
        for param in self.cfmodel.actions_embeddings.parameters():
            param.requires_grad = False

    def forward(self, user_ids):
        return self.cfmodel(user_ids)

    def to(self, device):
        super().to(device)
        self.cfmodel = self.cfmodel.to(device)
        self.user_transform = self.user_transform.to(device)
        self.action_transform = self.action_transform.to(device)
        return self

    def get_params(self):
        """Eval-mode embeddings (disables dropout in transforms)."""
        was_training = self.training
        self.eval()
        try:
            return self.cfmodel.get_params()
        finally:
            self.train(was_training)

    def clone(self):
        return LinearCFModel(
            num_users=self.cfmodel.users.size(0),
            num_actions=self.cfmodel.actions.size(0),
            embedding_dim=self.cfmodel.user_embeddings.embedding_dim,
            initial_user_embeddings=self.cfmodel.user_embeddings.weight.data.clone(),
            initial_actions_embeddings=self.cfmodel.actions_embeddings.weight.data.clone(),
            user_transform=self.user_transform,
            action_transform=self.action_transform,
            temperature=self.cfmodel.temperature,
            eps_greedy=self.cfmodel.eps_greedy,
            **self.cfmodel._popularity_kwargs(),
        )


class _OneHiddenMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: np.array, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # (B,)


@dataclass
class MLPRewardModel:
    """
    Replacement for RegressionModel using a 1-hidden-layer MLP on concatenated [context, action_emb].

    Methods:
      - fit(context, action, reward)
      - predict(context) -> (n, n_actions, len_list)
      - predict_pairs(context, action) -> (n,)
    """
    n_actions: int
    action_context: np.ndarray                 # (n_actions, d_action)
    len_list: int = 1

    hidden_dims: np.ndarray = field(default_factory=lambda: np.array([4, 18]))
    dropout: float = 0.3
    lr: float = 0.003
    weight_decay: float = 5e-5
    batch_size: int = 2048
    epochs: int = 20
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        # keep on CPU at construction time (avoids triggering CUDA init here)
        self.action_context_t = torch.tensor(self.action_context, dtype=torch.float32)  # CPU
        self.model = None


    def _ensure_on_device(self):
        # move tensors/model lazily when first used
        if self.device.startswith("cuda"):
            dev = torch.device(self.device)
        else:
            dev = torch.device("cpu")

        if self.action_context_t.device != dev:
            self.action_context_t = self.action_context_t.to(dev)
        if self.model is not None and next(self.model.parameters()).device != dev:
            self.model = self.model.to(dev)


    def _build_model(self, d_context: int):
        # self.model = _OneHiddenMLP(d_context * 3, np.array(self.hidden_dims), self.dropout).to(self.device)
        self.model = _OneHiddenMLP(d_context, np.array(self.hidden_dims), self.dropout).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_fn = nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def predict_pairs(self, context: np.ndarray, action: np.ndarray, pos: int = 0) -> np.ndarray:
        # pos kept for API compatibility; ignored (single model shared across positions)
        ctx = torch.tensor(context, dtype=torch.float32, device=self.device)
        act = torch.tensor(action, dtype=torch.long, device=self.device)
        aemb = self.action_context_t[act]
        # x = torch.cat([ctx, aemb, ctx * aemb], dim=1)
        x = ctx * aemb
        logits = self.model(x)
        probs = torch.sigmoid(logits)
        return probs.detach().cpu().numpy()

    def fit(self, context: np.ndarray, action: np.ndarray, reward: np.ndarray, **kwargs) -> None:
        # kwargs ignored (pscore, position, action_dist) for simplicity
        self._ensure_on_device()
        context = np.asarray(context, dtype=np.float32)
        action = np.asarray(action, dtype=np.int64)
        reward = np.asarray(reward, dtype=np.float32)

        if self.model is None:
            self._build_model(d_context=context.shape[1])

        ctx = torch.tensor(context, dtype=torch.float32)
        act = torch.tensor(action, dtype=torch.long)
        y = torch.tensor(reward, dtype=torch.float32)

        ds = TensorDataset(ctx, act, y)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)

        self.model.train()
        for _ in range(self.epochs):
            for ctx_b, act_b, y_b in dl:
                ctx_b = ctx_b.to(self.device)
                act_b = act_b.to(self.device)
                y_b = y_b.to(self.device)

                aemb = self.action_context_t[act_b]
                # x = torch.cat([ctx_b, aemb, ctx_b * aemb], dim=1)
                x = ctx_b * aemb

                logits = self.model(x)
                loss = self.loss_fn(logits, y_b)

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()

    @torch.no_grad()
    def predict(self, context: np.ndarray) -> np.ndarray:
        """
        Returns q_hat with shape (n, n_actions, len_list) like the original RegressionModel.
        """
        context = np.asarray(context, dtype=np.float32)
        n = context.shape[0]

        ctx = torch.tensor(context, dtype=torch.float32, device=self.device)
        A = self.action_context_t  # (n_actions, d_action)

        # build all (context, action) pairs in a batched way: (n*n_actions, d_ctx+d_act)
        # do it chunked to avoid big memory spikes
        out = np.zeros((n, self.n_actions, self.len_list), dtype=np.float32)

        self.model.eval()

        chunk = 2048  # contexts per chunk
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            ctx_c = ctx[s:e]                     # (B, d_ctx)
            B = ctx_c.shape[0]

            # expand to (B, n_actions, *)
            ctx_exp = ctx_c[:, None, :].expand(B, self.n_actions, ctx_c.shape[1])
            act_exp = A[None, :, :].expand(B, self.n_actions, A.shape[1])

            # x = torch.cat([ctx_exp, act_exp, ctx_exp * act_exp], dim=2).reshape(-1, ctx_c.shape[1] + A.shape[1])
            x = (ctx_exp * act_exp).reshape(-1, ctx_c.shape[1])
            probs = torch.sigmoid(self.model(x)).reshape(B, self.n_actions)

            out[s:e, :, 0] = probs.detach().cpu().numpy()

        return out


@dataclass
class RegressionModel(BaseEstimator):
    """Machine learning model to estimate the reward function (:math:`q(x,a):= \\mathbb{E}[r|x,a]`).

    Note
    -------
    Reward :math:`r` must be either binary or continuous.

    Parameters
    ------------
    base_model: BaseEstimator
        A machine learning model used to estimate the reward function.

    n_actions: int
        Number of actions.

    len_list: int, default=1
        Length of a list of actions in a recommendation/ranking inferface, slate size.
        When Open Bandit Dataset is used, 3 should be set.

    action_context: array-like, shape (n_actions, dim_action_context), default=None
        Context vectors characterizing actions (i.e., a vector representation or an embedding of each action).
        If None, one-hot encoding of the action variable is used as default.

    fitting_method: str, default='normal'
        Method to fit the regression model.
        Must be one of ['normal', 'iw', 'mrdr'] where 'iw' stands for importance weighting and
        'mrdr' stands for more robust doubly robust.

    References
    -----------
    Mehrdad Farajtabar, Yinlam Chow, and Mohammad Ghavamzadeh.
    "More Robust Doubly Robust Off-policy Evaluation.", 2018.

    Yi Su, Maria Dimakopoulou, Akshay Krishnamurthy, and Miroslav Dudik.
    "Doubly Robust Off-Policy Evaluation with Shrinkage.", 2020.

    Yusuke Narita, Shota Yasui, and Kohei Yata.
    "Off-policy Bandit and Reinforcement Learning.", 2020.

    """

    base_model: BaseEstimator
    n_actions: int
    len_list: int = 1
    action_context: Optional[np.ndarray] = None
    fitting_method: str = "normal"
    features: str = "concat"

    def __post_init__(self) -> None:
        """Initialize Class."""
        check_scalar(self.n_actions, "n_actions", int, min_val=2)
        check_scalar(self.len_list, "len_list", int, min_val=1)
        if not (
            isinstance(self.fitting_method, str)
            and self.fitting_method in ["normal", "iw", "mrdr"]
        ):
            raise ValueError(
                f"`fitting_method` must be one of 'normal', 'iw', or 'mrdr', but {self.fitting_method} is given"
            )
        if self.features not in REWARD_FEATURES:
            raise ValueError(f"`features` must be one of {REWARD_FEATURES}, but {self.features} is given")
        if not isinstance(self.base_model, BaseEstimator):
            raise ValueError(
                "`base_model` must be BaseEstimator or a child class of BaseEstimator"
            )

        self.base_model_list = [
            clone(self.base_model) for _ in np.arange(self.len_list)
        ]
        if self.action_context is None:
            self.action_context = np.eye(self.n_actions, dtype=int)

    def fit(
        self,
        context: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        pscore: Optional[np.ndarray] = None,
        position: Optional[np.ndarray] = None,
        action_dist: Optional[np.ndarray] = None,
    ) -> None:
        """Fit the regression model on given logged bandit data.

        Parameters
        ----------
        context: array-like, shape (n_rounds, dim_context)
            Context vectors observed for each data in logged bandit data, i.e., :math:`x_i`.

        action: array-like, shape (n_rounds,)
            Actions sampled by the logging/behavior policy for each data in logged bandit data, i.e., :math:`a_i`.

        reward: array-like, shape (n_rounds,)
            Rewards observed for each data in logged bandit data, i.e., :math:`r_i`.

        pscore: array-like, shape (n_rounds,)
            Action choice probabilities of the logging/behavior policy (propensity scores), i.e., :math:`\\pi_b(a_i|x_i)`.
            If None, behavior policy is assumed to be uniform.

        position: array-like, shape (n_rounds,), default=None
            Indices to differentiate positions in a recommendation interface where the actions are presented.
            If None, a regression model assumes that only a single action is chosen for each data.
            When `len_list` > 1, an array must be given as `position`.

        action_dist: array-like, shape (n_rounds, n_actions, len_list), default=None
            Action choice probabilities of the evaluation policy (can be deterministic), i.e., :math:`\\pi_e(a_i|x_i)`.
            When either 'iw' or 'mrdr' is set to `fitting_method`, `action_dist` must be given.

        """
        check_bandit_feedback_inputs(
            context=context,
            action=action,
            reward=reward,
            pscore=pscore,
            position=position,
            action_context=self.action_context,
        )
        n = context.shape[0]

        if position is None or self.len_list == 1:
            position = np.zeros_like(action)
        else:
            if position.max() >= self.len_list:
                raise ValueError(
                    f"`position` elements must be smaller than `len_list`, but the maximum value is {position.max()} (>= {self.len_list})"
                )
        if self.fitting_method in ["iw", "mrdr"]:
            if not (isinstance(action_dist, np.ndarray) and action_dist.ndim == 3):
                raise ValueError(
                    "when `fitting_method` is either 'iw' or 'mrdr', `action_dist` (a 3-dimensional ndarray) must be given"
                )
            if action_dist.shape != (n, self.n_actions, self.len_list):
                raise ValueError(
                    f"shape of `action_dist` must be (n_rounds, n_actions, len_list)=({n, self.n_actions, self.len_list}), but is {action_dist.shape}"
                )
            if not np.allclose(action_dist.sum(axis=1), 1):
                raise ValueError("`action_dist` must be a probability distribution")
        if pscore is None:
            pscore = np.ones_like(action) / self.n_actions

        for pos_ in np.arange(self.len_list):
            idx = position == pos_
            X = self._pre_process_for_reg_model(
                context=context[idx],
                action=action[idx],
                action_context=self.action_context,
            )
            if X.shape[0] == 0:
                raise ValueError(f"No training data at position {pos_}")
            # train the base model according to the given `fitting method`
            y_sub = np.asarray(reward[idx], dtype=np.float64).ravel()
            if self.fitting_method == "normal":
                self.base_model_list[pos_] = _fit_classifier_handling_single_class(
                    self.base_model_list[pos_], X, y_sub
                )
            else:
                action_dist_at_pos = action_dist[np.arange(n), action, pos_][idx]
                if self.fitting_method == "iw":
                    sample_weight = action_dist_at_pos / pscore[idx]
                    self.base_model_list[pos_] = _fit_classifier_handling_single_class(
                        self.base_model_list[pos_],
                        X,
                        y_sub,
                        sample_weight=sample_weight,
                    )
                elif self.fitting_method == "mrdr":
                    sample_weight = action_dist_at_pos
                    sample_weight *= 1.0 - pscore[idx]
                    sample_weight /= pscore[idx] ** 2
                    self.base_model_list[pos_] = _fit_classifier_handling_single_class(
                        self.base_model_list[pos_],
                        X,
                        y_sub,
                        sample_weight=sample_weight,
                    )

    def predict(self, context: np.ndarray) -> np.ndarray:
        """Predict the reward function.

        Parameters
        -----------
        context: array-like, shape (n_rounds_of_new_data, dim_context)
            Context vectors of new data.

        Returns
        -----------
        q_hat: array-like, shape (n_rounds_of_new_data, n_actions, len_list)
            Expected rewards of new data estimated by the regression model.

        """
        n = context.shape[0]
        q_hat = np.zeros((n, self.n_actions, self.len_list))
        for action_ in np.arange(self.n_actions):
            for pos_ in np.arange(self.len_list):
                X = self._pre_process_for_reg_model(
                    context=context,
                    action=action_ * np.ones(n, int),
                    action_context=self.action_context,
                )
                q_hat_ = (
                    self.base_model_list[pos_].predict_proba(X)[:, 1]
                    if is_classifier(self.base_model_list[pos_])
                    else self.base_model_list[pos_].predict(X)
                )
                q_hat[np.arange(n), action_, pos_] = q_hat_
        return q_hat

    def fit_predict(
        self,
        context: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        pscore: Optional[np.ndarray] = None,
        position: Optional[np.ndarray] = None,
        action_dist: Optional[np.ndarray] = None,
        n_folds: int = 1,
        random_state: Optional[int] = None,
    ) -> np.ndarray:
        """Fit the regression model on given logged bandit data and estimate the expected rewards on the same data.

        Note
        ------
        When `n_folds` is larger than 1, the cross-fitting procedure is applied.
        See the reference for the details about the cross-fitting technique.

        Parameters
        ----------
        context: array-like, shape (n_rounds, dim_context)
            Context vectors observed for each data in logged bandit data, i.e., :math:`x_i`.

        action: array-like, shape (n_rounds,)
            Actions sampled by the logging/behavior policy for each data in logged bandit data, i.e., :math:`a_i`.

        reward: array-like, shape (n_rounds,)
            Rewards observed for each data in logged bandit data, i.e., :math:`r_i`.

        pscore: array-like, shape (n_rounds,), default=None
            Action choice probabilities (propensity score) of a behavior policy
            in the training set of logged bandit data.
            If None, the the behavior policy is assumed to be uniform random.

        position: array-like, shape (n_rounds,), default=None
            Indices to differentiate positions in a recommendation interface where the actions are presented.
            If None, a regression model assumes that only a single action is chosen for each data.
            When `len_list` > 1, an array must be given as `position`.

        action_dist: array-like, shape (n_rounds, n_actions, len_list), default=None
            Action choice probabilities of the evaluation policy (can be deterministic), i.e., :math:`\\pi_e(a_i|x_i)`.
            When either 'iw' or 'mrdr' is set to `fitting_method`, `action_dist` must be given.

        n_folds: int, default=1
            Number of folds in the cross-fitting procedure.
            When 1 is given, the regression model is trained on the whole logged bandit data.
            Please refer to https://arxiv.org/abs/2002.08536 about the details of the cross-fitting procedure.

        random_state: int, default=None
            `random_state` affects the ordering of the indices, which controls the randomness of each fold.
            See https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html for the details.

        Returns
        -----------
        q_hat: array-like, shape (n_rounds, n_actions, len_list)
            Expected rewards of new data estimated by the regression model.

        """
        check_bandit_feedback_inputs(
            context=context,
            action=action,
            reward=reward,
            pscore=pscore,
            position=position,
            action_context=self.action_context,
        )
        n_rounds = context.shape[0]

        check_scalar(n_folds, "n_folds", int, min_val=1)
        check_random_state(random_state)

        if position is None or self.len_list == 1:
            position = np.zeros_like(action)
        else:
            if position.max() >= self.len_list:
                raise ValueError(
                    f"`position` elements must be smaller than `len_list`, but the maximum value is {position.max()} (>= {self.len_list})"
                )
        if self.fitting_method in ["iw", "mrdr"]:
            if not (isinstance(action_dist, np.ndarray) and action_dist.ndim == 3):
                raise ValueError(
                    "when `fitting_method` is either 'iw' or 'mrdr', `action_dist` (a 3-dimensional ndarray) must be given"
                )
            if action_dist.shape != (n_rounds, self.n_actions, self.len_list):
                raise ValueError(
                    f"shape of `action_dist` must be (n_rounds, n_actions, len_list)=({n_rounds, self.n_actions, self.len_list}), but is {action_dist.shape}"
                )
        if pscore is None:
            pscore = np.ones_like(action) / self.n_actions

        if n_folds == 1:
            self.fit(
                context=context,
                action=action,
                reward=reward,
                pscore=pscore,
                position=position,
                action_dist=action_dist,
            )
            return self.predict(context=context)
        else:
            q_hat = np.zeros((n_rounds, self.n_actions, self.len_list))
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        kf.get_n_splits(context)
        for train_idx, test_idx in kf.split(context):
            action_dist_tr = (
                action_dist[train_idx] if action_dist is not None else action_dist
            )
            self.fit(
                context=context[train_idx],
                action=action[train_idx],
                reward=reward[train_idx],
                pscore=pscore[train_idx],
                position=position[train_idx],
                action_dist=action_dist_tr,
            )
            q_hat[test_idx, :, :] = self.predict(context=context[test_idx])
        return q_hat

    def linear_qhat_parts(self, pos: int = 0):
        """(w_context, action_scores, kind, w_interaction) for a vectorized q_hat.

        With a binary ``LogisticRegression`` (link = expit; action_scores includes the
        intercept):
          concat:       q_hat(x, a) = expit(x @ w_context + action_scores[a])
          interaction:  q_hat(x, a) = expit(x @ w_context + action_scores[a]
                                            + (x * w_interaction) @ action_context[a])
        ``w_interaction`` is None for concat. The single-class constant model gives kind
        "constant" (action_scores = its prediction). Returns None otherwise, e.g. a
        subclass that overrides ``_pre_process_for_reg_model``.
        """
        if type(self)._pre_process_for_reg_model is not RegressionModel._pre_process_for_reg_model:
            return None
        model = self.base_model_list[pos]
        n_actions = int(np.asarray(self.action_context).shape[0])
        if isinstance(model, _ConstantBinaryProbaClassifier):
            # Mirror predict_pairs exactly (is_classifier decides predict_proba vs predict).
            x0 = np.zeros((1, 1))
            value = (
                model.predict_proba(x0)[0, 1] if is_classifier(model) else model.predict(x0)[0]
            )
            return None, np.full(n_actions, float(value), dtype=np.float64), "constant", None
        if (
            isinstance(model, LogisticRegression)
            and getattr(model, "coef_", None) is not None
            and model.coef_.shape[0] == 1
            and len(model.classes_) == 2
        ):
            coef = np.asarray(model.coef_[0], dtype=np.float64)
            action_context = np.asarray(self.action_context)
            d_a = action_context.shape[1]
            w_interaction = None
            if self.features == "interaction":
                w_interaction = coef[-d_a:]
                coef = coef[:-d_a]
            d_x = coef.shape[0] - d_a
            action_scores = action_context @ coef[d_x:] + float(model.intercept_[0])
            return coef[:d_x], np.asarray(action_scores, dtype=np.float64), "logistic", w_interaction
        return None

    def predict_user_action_block(
        self, context: np.ndarray, action_start: int, action_end: int
    ) -> np.ndarray:
        """q_hat for every context row × actions[action_start:action_end]; (n, n_a, len_list).

        Same values as ``predict`` restricted to the block; linear models use one
        outer sum instead of one ``predict_proba`` call per action.
        """
        context = np.asarray(context)
        n = int(context.shape[0])
        a0, a1 = int(action_start), int(action_end)
        out = np.zeros((n, a1 - a0, self.len_list), dtype=np.float64)
        for pos_ in range(self.len_list):
            parts = self.linear_qhat_parts(pos_)
            if parts is None:
                for local_a, action_ in enumerate(range(a0, a1)):
                    out[:, local_a, pos_] = self.predict_pairs(
                        context, np.full(n, action_, dtype=int), pos=pos_
                    )
                continue
            w_context, action_scores, kind, w_interaction = parts
            if kind == "constant":
                out[:, :, pos_] = action_scores[a0:a1][None, :]
            else:
                logits = (context @ w_context)[:, None] + action_scores[None, a0:a1]
                if w_interaction is not None:
                    logits += (context * w_interaction) @ np.asarray(self.action_context)[a0:a1].T
                out[:, :, pos_] = expit(logits)
        return out

    def predict_pairs(self, context: np.ndarray, action: np.ndarray, pos: int = 0) -> np.ndarray:
        """
        Predict q_hat for logged pairs (context[i], action[i]) at a single position.
        Returns shape (n,).
        """
        context = np.asarray(context)
        action = np.asarray(action, dtype=int)

        assert context.shape[0] == action.shape[0], "context and action must have same length"
        assert 0 <= pos < self.len_list, f"pos must be in [0, {self.len_list-1}]"

        X = self._pre_process_for_reg_model(
            context=context,
            action=action,
            action_context=self.action_context,
        )

        model = self.base_model_list[pos]
        q_hat = (
            model.predict_proba(X)[:, 1]
            if is_classifier(model)
            else model.predict(X)
        )
        return q_hat

    def _pre_process_for_reg_model(
        self,
        context: np.ndarray,
        action: np.ndarray,
        action_context: np.ndarray,
    ) -> np.ndarray:
        """Preprocess feature vectors to train a regression model.

        Note
        -----
        Please override this method if you want to use another feature enginnering
        for training the regression model.

        Parameters
        -----------
        context: array-like, shape (n_rounds,)
            Context vectors observed for each data in logged bandit data, i.e., :math:`x_i`.

        action: array-like, shape (n_rounds,)
            Actions sampled by the logging/behavior policy for each data in logged bandit data, i.e., :math:`a_i`.

        action_context: array-like, shape shape (n_actions, dim_action_context)
            Context vectors characterizing actions (i.e., a vector representation or an embedding of each action).

        """
        action_x = action_context[action]
        if self.features == "interaction":
            return np.c_[context, action_x, context * action_x]
        return np.c_[context, action_x]