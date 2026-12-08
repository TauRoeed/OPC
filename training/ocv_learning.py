"""Path-wise off-policy cross-validation for the learning surrogate.

At a frozen policy, each candidate surrogate is scored by the squared gap between
its value estimate on one side of a split and an IPS validator on the other.
The next training step uses the surrogate with the smallest one-standard-error
upper bound. This module only scores a frozen policy. It does not update one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Trainable set. Tie-break is this order: a numerical tie keeps the calmer surrogate.
SURROGATES = ("dm", "ips_clip10", "dr_clip10", "dr_raw")
# Validator ESS / n below this marks the epoch unresolved. The ESS note's collapsed
# regime sits at about one percent of the log; the note itself does not lock a cutoff.
ESS_FLOOR = 0.01
INITIAL_SURROGATE = "dr_clip10"
MIN_SLICE = 0.05


@dataclass(frozen=True)
class OCVChoice:
    name: str
    unresolved: bool
    ess_frac: float
    mean_loss: dict[str, float]
    upper: dict[str, float]
    n_candidate: dict[str, int]


def _std(x: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    return float(np.std(x, ddof=1))


def _slice_sizes(candidate: np.ndarray, validator: np.ndarray) -> tuple[int, int]:
    n = int(candidate.shape[0])
    if n != int(validator.shape[0]):
        raise ValueError("candidate and validator must have the same length")
    if n < 2:
        raise ValueError("need at least two rows to split")
    floor = max(1, int(np.floor(MIN_SLICE * n)))
    floor = min(floor, n // 2)
    sigma_c = _std(candidate)
    sigma_v = _std(validator)
    if sigma_c + sigma_v <= 0.0:
        n_cand = n // 2
    else:
        n_cand = int(round(n * sigma_c / (sigma_c + sigma_v)))
    n_cand = int(np.clip(n_cand, floor, n - floor))
    return n_cand, n - n_cand


def _ess_frac(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    n = int(w.shape[0])
    if n == 0:
        return 0.0
    ess = float((w.sum() ** 2) / ((w * w).sum() + 1e-30))
    return ess / float(n)


def select_surrogate(
    values: dict[str, np.ndarray],
    validator: np.ndarray,
    weights: np.ndarray,
    *,
    k: int,
    rng: np.random.Generator,
    ess_floor: float = ESS_FLOOR,
    eligible: tuple[str, ...] = SURROGATES,
) -> OCVChoice:
    """Score every key in ``values``. Only ``eligible`` names can be chosen.

    ``validator`` is the per-row IPS value. ``weights`` are the raw importance
    weights used for the ESS gate. Splits are Monte Carlo permutations; each
    candidate keeps a prefix sized to its variance and the validator's.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    missing = [name for name in eligible if name not in values]
    if missing:
        raise KeyError(f"missing surrogates: {missing}")
    validator = np.asarray(validator, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = int(validator.shape[0])
    arrays = {name: np.asarray(val, dtype=np.float64) for name, val in values.items()}
    for name, arr in arrays.items():
        if arr.shape != (n,):
            raise ValueError(f"{name} has shape {arr.shape}, expected {(n,)}")
    if weights.shape != (n,):
        raise ValueError(f"weights have shape {weights.shape}, expected {(n,)}")

    perms = [rng.permutation(n) for _ in range(int(k))]
    mean_loss: dict[str, float] = {}
    upper: dict[str, float] = {}
    n_candidate: dict[str, int] = {}
    ess_of: dict[str, float] = {}
    for name, arr in arrays.items():
        n_cand, _n_val = _slice_sizes(arr, validator)
        n_candidate[name] = n_cand
        losses = np.empty(int(k), dtype=np.float64)
        ess = np.empty(int(k), dtype=np.float64)
        for i, perm in enumerate(perms):
            cand = perm[:n_cand]
            held = perm[n_cand:]
            gap = float(arr[cand].mean() - validator[held].mean())
            losses[i] = gap * gap
            ess[i] = _ess_frac(weights[held])
        mean = float(losses.mean())
        se = 0.0 if int(k) == 1 else float(losses.std(ddof=1) / np.sqrt(int(k)))
        mean_loss[name] = mean
        upper[name] = mean + se
        ess_of[name] = float(ess.mean())

    ranked = sorted(eligible, key=lambda name: (upper[name], eligible.index(name)))
    winner = ranked[0]
    ess_frac = ess_of[winner]
    # Unresolved does not change ``name``. The trainer keeps the previous surrogate.
    return OCVChoice(
        name=winner,
        unresolved=bool(ess_frac < float(ess_floor)),
        ess_frac=ess_frac,
        mean_loss=mean_loss,
        upper=upper,
        n_candidate=n_candidate,
    )
