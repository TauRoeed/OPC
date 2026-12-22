"""Selector checks for path-wise off-policy cross-validation. No training, no GPU."""

import numpy as np

from training.ocv_learning import choice_from_split_losses, select_surrogate


def _choice(values, validator, weights, *, k=30, seed=0, eligible=None):
    kwargs = {}
    if eligible is not None:
        kwargs["eligible"] = eligible
    return select_surrogate(
        values, validator, weights, k=k, rng=np.random.default_rng(seed), **kwargs,
    )


def test_point_mass_weights_prefer_dr_over_raw_ips():
    """Rare huge weights. IPS is unbiased but spiky. DR matches it with no spike.

    The direct method equals DR here, so a tie goes to the direct method. Raw IPS
    must still lose to DR on the one-standard-error bound.
    """
    n = 8000
    heavy = np.zeros(n, dtype=bool)
    heavy[:80] = True
    weights = np.where(heavy, 30.0, 1.0)
    reward = np.where(heavy, 1.0, 0.0)
    q_a = reward.copy()
    direct = np.full(n, 0.3)
    ips = weights * reward
    clipped = np.minimum(weights, 10.0)
    values = {
        "dm": direct,
        "ips_raw": ips,
        "ips_clip10": clipped * reward,
        "dr_raw": direct + weights * (reward - q_a),
        "dr_clip10": direct + clipped * (reward - q_a),
    }
    choice = _choice(
        values, ips, weights, eligible=("dm", "ips_raw", "ips_clip10", "dr_raw", "dr_clip10"),
    )
    assert not choice.unresolved
    assert choice.ess_frac > 0.01
    assert choice.name != "ips_raw"
    assert choice.upper["dr_raw"] < choice.upper["ips_raw"]


def test_tiny_ess_keeps_the_decision_unresolved():
    n = 2000
    weights = np.full(n, 1.0)
    weights[0] = 1e6
    reward = np.full(n, 0.2)
    direct = np.full(n, 0.2)
    ips = weights * reward
    values = {
        "dm": direct,
        "ips_clip10": np.minimum(weights, 10.0) * reward,
        "dr_raw": direct,
        "dr_clip10": direct,
    }
    choice = _choice(values, ips, weights, k=8, seed=1)
    assert choice.unresolved
    assert choice.ess_frac < 0.01


def test_gradient_distance_prefers_the_closer_stable_slope():
    """One-SE on squared gradient distances. The calm match beats a noisy one."""
    close = np.full(12, 0.01)
    noisy = np.array([0.0, 0.0, 0.0, 4.0] * 3, dtype=np.float64)
    choice = choice_from_split_losses(
        {"dm": close, "ips_clip10": noisy, "dr_clip10": close * 2, "dr_raw": close * 3},
        {name: 0.4 for name in ("dm", "ips_clip10", "dr_clip10", "dr_raw")},
    )
    assert not choice.unresolved
    assert choice.name == "dm"
    assert choice.upper["dm"] < choice.upper["ips_clip10"]


def test_lower_t_bound_uses_the_student_critical_value():
    """Equal means. The lower t bound of the negative loss keeps the calmer clip."""
    from scipy.stats import t

    calm = np.full(10, 1.0)
    noisy = np.array([0.0, 2.0] * 5, dtype=np.float64)
    names = ("raw", "m100", "m10", "m1")
    choice = choice_from_split_losses(
        {"raw": noisy, "m100": calm, "m10": calm + 0.5, "m1": calm + 1.0},
        {name: 0.5 for name in names},
        eligible=names,
        confidence=0.95,
    )
    crit = float(t.ppf(0.95, 9))
    se = float(noisy.std(ddof=1) / np.sqrt(noisy.size))
    assert choice.name == "m100"
    assert abs(choice.t_crit - crit) < 1e-12
    assert abs(choice.upper["raw"] - (1.0 + crit * se)) < 1e-12
    assert choice.upper["raw"] > choice.upper["m100"]
