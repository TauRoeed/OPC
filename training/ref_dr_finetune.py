"""Sequential DR fine-tune of CausE / BLOB ranking vectors (Phase-2b H-C lean).

After the native CausE / BLOB fit, copy the prediction's ranking vectors into a free
dot-product softmax policy and continue with raw DR on logged rows; selection is by
val DR-LB (same as ``hybrid_seq``). Does not mix ELBO/CausE loss with DR in one step.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.simulation_utils import CustomCFDatasetPS, collate_prebatched


class RankingDotPolicy(nn.Module):
    """Softmax policy over free user/item ranking vectors (dot product)."""

    def __init__(self, ux: np.ndarray, ia: np.ndarray, *, temperature: float = 1.0):
        super().__init__()
        self.user = nn.Parameter(torch.as_tensor(np.asarray(ux, dtype=np.float32)))
        self.item = nn.Parameter(torch.as_tensor(np.asarray(ia, dtype=np.float32)))
        if self.user.ndim != 2 or self.item.ndim != 2 or self.user.shape[1] != self.item.shape[1]:
            raise ValueError(f"expected ux (nU,d), ia (nA,d); got {tuple(self.user.shape)}, {tuple(self.item.shape)}")
        self.temperature = float(temperature)

    def forward(self, user_ids: torch.Tensor) -> torch.Tensor:
        u = self.user[user_ids.long()]
        logits = u @ self.item.T / max(self.temperature, 1e-8)
        return torch.softmax(logits, dim=-1)

    def get_params(self):
        return self.user.detach(), self.item.detach()


def split_ft_epochs(native_epochs: int, ft_frac: float) -> int:
    """Fine-tune epochs = max(1, round(ft_frac * native_epochs)) when ft_frac>0; else 0."""
    f = float(ft_frac)
    if f <= 0.0:
        return 0
    return max(1, int(round(f * int(native_epochs))))


def dr_finetune_vectors(
    ux: np.ndarray,
    ia: np.ndarray,
    *,
    train_data: dict,
    scores_all,
    epochs: int,
    lr: float,
    device: torch.device | str,
    temperature: float = 1.0,
    batch_size: int = 1024,
    lr_decay: float = 1.0,
    use_log_trick: bool = False,
    train_weights: str = "none",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Raw-DR fine-tune of ranking vectors; returns (ux', ia', info)."""
    from training.trainer_trials import _policy_loss_from_name
    from training.training_utils import train

    epochs = int(epochs)
    info: dict[str, Any] = {"ft_epochs": epochs, "ft_lr": float(lr), "ft_finite": True}
    if epochs <= 0:
        return np.asarray(ux, dtype=np.float32), np.asarray(ia, dtype=np.float32), info

    model = RankingDotPolicy(ux, ia, temperature=temperature).to(device)
    ds = CustomCFDatasetPS(
        train_data["x_idx"],
        train_data["a"],
        train_data["r"],
        np.asarray(train_data["pscore"], dtype=np.float32),
    )
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=True,
        collate_fn=collate_prebatched,
        pin_memory=torch.device(device).type == "cuda",
    )
    criterion = _policy_loss_from_name(
        "dr",
        use_log_trick=bool(use_log_trick),
        propensity_mode="logged",
        train_weights=train_weights,
    )
    try:
        train(
            model,
            loader,
            scores_all,
            criterion=criterion,
            num_epochs=epochs,
            lr=float(lr),
            lr_decay=float(lr_decay),
            device=str(device),
        )
    except RuntimeError as e:
        if "non-finite" not in str(e):
            raise
        info["ft_finite"] = False
        info["ft_error"] = str(e)
        return np.asarray(ux, dtype=np.float32), np.asarray(ia, dtype=np.float32), info

    ux2, ia2 = model.get_params()
    return ux2.detach().float().cpu().numpy(), ia2.detach().float().cpu().numpy(), info
