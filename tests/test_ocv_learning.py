"""Selector checks for path-wise off-policy cross-validation. No training, no GPU."""

import numpy as np

from training.ocv_learning import select_surrogate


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
