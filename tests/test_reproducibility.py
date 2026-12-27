"""Determinism: identical seed -> identical dataset and split; different seed -> different data."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from kanof.data import generate_dataset, make_split


def test_dataset_is_deterministic(fast_cfg):
    ds_a = generate_dataset(fast_cfg, N=1)
    ds_b = generate_dataset(fast_cfg, N=1)
    assert np.array_equal(ds_a.density, ds_b.density)
    assert np.array_equal(ds_a.kinetic, ds_b.kinetic)
    assert np.array_equal(ds_a.potential, ds_b.potential)
    assert np.array_equal(ds_a.mu, ds_b.mu)


def test_different_seed_changes_dataset(fast_cfg):
    other = replace(fast_cfg, seed=fast_cfg.seed + 1)
    ds_a = generate_dataset(fast_cfg, N=1)
    ds_b = generate_dataset(other, N=1)
    assert not np.array_equal(ds_a.kinetic, ds_b.kinetic)


def test_split_is_deterministic_and_disjoint(fast_cfg):
    s1 = make_split(fast_cfg, N=1)
    s2 = make_split(fast_cfg, N=1)
    assert np.array_equal(s1.train, s2.train)
    assert np.array_equal(s1.val, s2.val)
    assert np.array_equal(s1.test, s2.test)
    # disjoint partitions
    all_idx = np.concatenate([s1.train, s1.val, s1.test])
    assert len(np.unique(all_idx)) == len(all_idx)


def test_per_system_rng_is_index_local(fast_cfg):
    """System i must be identical regardless of total M (per-system seeding contract)."""
    small = replace(fast_cfg, data=replace(fast_cfg.data, M=20))
    big = replace(fast_cfg, data=replace(fast_cfg.data, M=40))
    ds_small = generate_dataset(small, N=1)
    ds_big = generate_dataset(big, N=1)
    assert np.array_equal(ds_small.density[:20], ds_big.density[:20])
