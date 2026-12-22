"""A1: nested train prefixes share one logged pool (fixed reg/val; growing train)."""

from __future__ import annotations

import numpy as np
import pytest

from training.trainer_trials import LOGGED_RUN_IDX, LazyRegressionSplitCache


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    from test_reproducibility import _toy_embeddings

    from training.run_full_study import _dataset_paths
    from utils.simulation_utils import generate_dataset

    root = tmp_path_factory.mktemp("toy_nested")
    _toy_embeddings(root)
    up, ip, _, _ = _dataset_paths(root, "toy")
    return root, generate_dataset(
        {"bias": "medium", "ctr": 0.05}, seed=0, emb_x=np.load(up), emb_a=np.load(ip)
    )


def test_nested_prefixes_and_fixed_val_reg(toy):
    _, ds = toy
    sizes = [500, 1000, 2000]
    cache = LazyRegressionSplitCache(
        ds,
        sizes,
        val_size=400,
        val_min=400,
        condition_seed=7,
        regression_size=300,
        nested_train_prefixes=True,
    )
    bundles = {n: cache[(n, LOGGED_RUN_IDX)] for n in sizes}
    base = cache[(0, 0)]

    # Fixed val across all N (and baseline).
    val0 = bundles[sizes[0]]["val_idx"]
    for n in sizes[1:]:
        assert np.array_equal(bundles[n]["val_idx"], val0)
    assert np.array_equal(base["val_idx"], val0)

    # Fixed reg across all N.
    reg0 = bundles[sizes[0]]["reg_idx"]
    for n in sizes[1:]:
        assert np.array_equal(bundles[n]["reg_idx"], reg0)
        assert bundles[n]["reg_data"]["num_data"] == 300

    # Nested train prefixes of one shuffle.
    prev = None
    for n in sizes:
        idx = bundles[n]["train_idx"]
        assert len(idx) == n
        if prev is not None:
            assert np.array_equal(idx[: len(prev)], prev)
        prev = idx

    # Disjoint reg / train_max / val.
    train_max = set(bundles[sizes[-1]]["train_idx"].tolist())
    assert train_max.isdisjoint(set(reg0.tolist()))
    assert train_max.isdisjoint(set(val0.tolist()))
    assert set(reg0.tolist()).isdisjoint(set(val0.tolist()))

    # Same split_seed for every size (no train_size fold-in).
    seeds = {bundles[n]["split_seed"] for n in sizes}
    assert len(seeds) == 1
    assert all(bundles[n]["nested_train_prefixes"] for n in sizes)


def test_legacy_mode_still_independent_per_n(toy):
    _, ds = toy
    cache = LazyRegressionSplitCache(
        ds,
        [500, 1000],
        val_size=400,
        val_min=400,
        condition_seed=7,
        regression_size=300,
        nested_train_prefixes=False,
    )
    a = cache[(500, LOGGED_RUN_IDX)]
    b = cache[(1000, LOGGED_RUN_IDX)]
    assert a["split_seed"] != b["split_seed"]
    assert not a.get("nested_train_prefixes")


def test_nested_rejects_run_other_than_logged(toy):
    _, ds = toy
    cache = LazyRegressionSplitCache(
        ds, [500], val_size=200, val_min=200, condition_seed=0, regression_size=100, nested_train_prefixes=True
    )
    with pytest.raises(KeyError):
        _ = cache[(500, 1)]
