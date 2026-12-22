"""Phase-0 residual world: identity at gamma=0, logger freeze, single-q routing."""
import numpy as np
import pytest
import torch

from utils.residual_env import make_residual_env, parse_residual_spec, resolve_offset_prime
from utils.simulation_utils import SyntheticBanditEnv, _exact_value_torch, generate_dataset
from training.oracle_repair import true_q_rows


def _toy_emb(n_u=1200, n_a=900, d=16, seed=0):
    # BPR-like spread (same recipe as tests/test_world.py) so best-item CTR 30% is reachable.
    rng = np.random.default_rng(seed)
    X = rng.normal(size=d) + 0.6 * rng.normal(size=(n_u, d))
    A = rng.normal(size=d) + rng.gamma(2.0, 0.4, size=(n_a, 1)) * rng.normal(size=(n_a, d))
    return X.astype(np.float32), A.astype(np.float32)


def _params(**extra):
    return {"bias": "none", "ctr": 0.05, "best_ctr": 0.20, "strict": False, **extra}


def test_parse_residual_spec():
    assert parse_residual_spec(None)["m"] == 4
    sp = parse_residual_spec("s=0.5,m=8,psi=square")
    assert sp["s"] == 0.5 and sp["m"] == 8 and sp["psi"] == "square"


def test_catalog_amp_sqrt_na_scales_phi():
    from utils.residual_env import resolve_catalog_amp, format_residual_spec

    sp = parse_residual_spec("s=1,m=4,psi=tanh,catalog_amp_mode=sqrt_na")
    assert abs(resolve_catalog_amp(6038, 3533, sp) - 1.0) < 1e-9
    amp = resolve_catalog_amp(73417, 10803, sp)
    assert abs(amp - np.sqrt(10803 / 3533)) < 1e-9
    X, A = _toy_emb(n_u=200, n_a=150, d=8, seed=1)
    base = SyntheticBanditEnv(emb_x=X, emb_a=A, scale=2.0, offset=-3.0, ctr=0.05)
    env1 = make_residual_env(base, gamma=1.0, kind="rstar", seed=5, alpha=1.0, spec=sp)
    sp0 = parse_residual_spec("s=1,m=4,psi=tanh,catalog_amp_mode=none")
    env0 = make_residual_env(base, gamma=1.0, kind="rstar", seed=5, alpha=1.0, spec=sp0)
    # same factors up to amp on fu
    ratio = float(np.linalg.norm(env1.fu) / np.linalg.norm(env0.fu))
    expect = resolve_catalog_amp(X.shape[0], A.shape[0], sp)
    assert abs(ratio - expect) < 1e-6
    assert "catalog_amp_mode=sqrt_na" in format_residual_spec(sp, kind="rstar")


def test_support_topk_renorms_phi_sd():
    from utils.residual_env import _phi_sd_on_clean_topk, format_residual_spec

    X, A = _toy_emb(n_u=300, n_a=200, d=8, seed=2)
    base = SyntheticBanditEnv(emb_x=X, emb_a=A, scale=2.0, offset=-3.0, ctr=0.05)
    sp = parse_residual_spec("s=1,m=4,psi=tanh,phi_norm=support_topk,support_k=40")
    env = make_residual_env(base, gamma=1.0, kind="rstar", seed=7, alpha=1.0, spec=sp)
    sd = _phi_sd_on_clean_topk(env, 40)
    assert abs(sd - 1.0) < 0.05
    assert env.diagnostics.get("phi_norm") == "support_topk"
    assert "phi_norm=support_topk" in format_residual_spec(sp, kind="rstar")


def test_gamma0_matches_base_reward():
    X, A = _toy_emb()
    ds0 = generate_dataset(_params(residual_gamma=0.0), seed=7, emb_x=X, emb_a=A)
    ds1 = generate_dataset(_params(residual_gamma=0.0, residual_kind="rstar"), seed=7, emb_x=X, emb_a=A)
    rng = np.random.default_rng(1)
    u = rng.integers(0, X.shape[0], size=5000)
    a = rng.integers(0, A.shape[0], size=5000)
    q0 = ds0["env"].reward_prob(u, a)
    q1 = ds1["env"].reward_prob(u, a)
    assert np.array_equal(q0, q1)
    assert ds0["policy_temperature"] == ds1["policy_temperature"]
    assert np.array_equal(ds0["our_x"], ds1["our_x"])
    assert np.array_equal(ds0["our_a"], ds1["our_a"])


@pytest.mark.parametrize("kind", ["rstar", "pl", "nc1", "rsquare"])
def test_logger_frozen_across_gamma(kind):
    X, A = _toy_emb()
    base = generate_dataset(_params(), seed=11, emb_x=X, emb_a=A)
    hi = generate_dataset(_params(residual_gamma=1.0, residual_kind=kind), seed=11, emb_x=X, emb_a=A)
    assert hi["policy_temperature"] == base["policy_temperature"]
    assert np.array_equal(hi["our_x"], base["our_x"])
    assert np.array_equal(hi["our_a"], base["our_a"])
    assert abs(hi["world"]["reference_ctr"] - 0.05) < 1e-6


def test_single_q_routing_rstar():
    X, A = _toy_emb()
    ds = generate_dataset(_params(residual_gamma=1.0, residual_kind="rstar"), seed=3, emb_x=X, emb_a=A)
    env = ds["env"]
    users = np.arange(min(40, X.shape[0]))
    q_block = env.reward_prob_block(users, 0, A.shape[0])
    # reward_prob pairs
    uu = np.repeat(users, A.shape[0])
    aa = np.tile(np.arange(A.shape[0]), len(users))
    q_pairs = env.reward_prob(uu, aa).reshape(len(users), A.shape[0])
    assert np.max(np.abs(q_block - q_pairs)) < 1e-6
    # true_q_rows
    clean = torch.as_tensor(env.emb_a, dtype=torch.float32)
    q_t = true_q_rows(ds, torch.as_tensor(users), clean).numpy()
    assert np.max(np.abs(q_block.astype(np.float32) - q_t)) < 2e-6
    # exact value path finishes
    v = _exact_value_torch(ds, torch.device("cpu"), user_emb=ds["our_x"], item_emb=ds["our_a"],
                           temperature=ds["policy_temperature"])
    assert np.isfinite(v)


def test_offset_resolve_hits_target():
    X, A = _toy_emb(n_u=120, n_a=90, d=8)
    base = SyntheticBanditEnv(emb_x=X, emb_a=A, scale=2.0, offset=-3.0, ctr=0.05)
    env = make_residual_env(base, gamma=1.0, kind="rstar", seed=5, alpha=1.5)
    rng = np.random.default_rng(0)
    users = rng.integers(0, X.shape[0], size=2000)
    actions = rng.integers(0, A.shape[0], size=2000)
    resolve_offset_prime(env, users, actions, target_ctr=0.05)
    q = env.reward_prob(users, actions)
    assert abs(float(q.mean()) - 0.05) < 1e-8
