"""Dataset shape/dtype and physical-sanity tests."""

from __future__ import annotations

import numpy as np

from kanof.data import gaussian_wells_potential, generate_dataset


def test_dataset_shapes_and_dtypes(fast_cfg, fast_ds_n1):
    ds = fast_ds_n1
    G, M = fast_cfg.grid.G, fast_cfg.data.M
    assert ds.density.shape == (M, G)
    assert ds.potential.shape == (M, G)
    assert ds.kinetic.shape == (M,)
    assert ds.mu.shape == (M,)
    assert ds.eigenvalues.shape == (M, 1)
    assert ds.density.dtype == np.float64
    assert ds.kinetic.dtype == np.float64


def test_dataset_physics(fast_ds_n1):
    ds = fast_ds_n1
    integrals = ds.density.sum(axis=1) * ds.h
    assert np.allclose(integrals, 1.0, atol=1e-9)      # N=1
    assert np.all(ds.kinetic > 0)
    assert np.all(np.isfinite(ds.kinetic))
    # density should be non-negative everywhere
    assert np.all(ds.density >= -1e-12)


def test_density_stays_inside_box(fast_ds_n1):
    """Most of the density sits away from the walls (centers are kept interior)."""
    ds = fast_ds_n1
    edge = max(1, int(0.05 * ds.G))
    inside = ds.density[:, edge:-edge].sum(axis=1)
    total = ds.density.sum(axis=1)
    assert np.mean(inside / total) > 0.9


def test_potential_is_negative_sum_of_wells(fast_cfg):
    x = np.linspace(0.1, 0.9, 50)
    v = gaussian_wells_potential(x, np.array([2.0]), np.array([0.1]), np.array([0.5]))
    assert np.all(v <= 0)
    assert v.argmin() == np.argmin(np.abs(x - 0.5))   # deepest at the well center


def test_more_orbitals_more_kinetic_energy(fast_cfg):
    """For the same potentials, occupying more orbitals raises the kinetic energy."""
    ds1 = generate_dataset(fast_cfg, N=1)
    ds2 = generate_dataset(fast_cfg, N=2)
    assert np.mean(ds2.kinetic) > np.mean(ds1.kinetic)
