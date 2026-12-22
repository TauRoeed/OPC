"""Capacity rule of thumb: can logged NLL overfit a tiny batch?

Classic DL sanity: if the training recipe cannot drive train NLL ≪ H(ȳ) on
~64 labeled pairs, later misspec / capacity DiDs are confounded with a broken
optimizer or loss path — not with φ vs F.

Both ``linear`` and ``linear+mlp`` are expected to memorize *synthetic* tiny
labels (plenty of parameters vs 64 rows). Ranking those classes on the study
DGP is a separate probe (``probe_nll_overfit.py`` on ML worlds).
"""
import pytest

from training.nll_overfit_sanity import run_tiny_batch_nll_overfit


@pytest.mark.parametrize(
    "policy_transform,hidden",
    [
        ("linear", 64),
        ("linear+mlp", 64),
        ("linear+mlp", 256),
    ],
)
def test_nll_can_overfit_tiny_batch(policy_transform, hidden):
    r = run_tiny_batch_nll_overfit(
        policy_transform=policy_transform,
        hidden=hidden,
        n=64,
        steps=300,
        lr=5e-3,
        seed=0,
        device="cpu",
    )
    assert r.memorized, (
        f"{policy_transform}/h={hidden} failed tiny-batch overfit: "
        f"min_train_nll={r.train_nll_min:.4f} H(ybar)={r.H_ybar:.4f} "
        f"train/H={r.train_over_H:.3f} (want < 0.5)"
    )
    assert r.train_nll_min < 0.05
