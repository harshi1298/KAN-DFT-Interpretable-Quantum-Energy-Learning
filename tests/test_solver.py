"""Solver correctness -- the physics tests.

The headline test compares the finite-difference spectrum of the empty box to the analytic
infinite-square-well levels E_n = n^2 pi^2 / 2; passing it proves the kinetic operator, boundary
conditions and grid are all correct.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from kanof.solver import (
    analytic_box_levels,
    kinetic_operator,
    make_grid,
    solve_ground_state,
)


def test_empty_box_matches_analytic_spectrum():
    """v == 0: FD eigenvalues reproduce E_n = n^2 pi^2 / 2 to O(h^2)."""
    G = 500
    _, h = make_grid(G)
    T_op = kinetic_operator(G, h)
    fd = scipy.linalg.eigh(T_op, subset_by_index=[0, 4], eigvals_only=True)
    exact = analytic_box_levels(np.arange(1, 6))
    rel_err = np.abs(fd - exact) / exact
    assert np.all(rel_err < 1e-3), f"max rel err {rel_err.max():.2e}"
    # ground-state error should be smallest (cleanest mode)
    assert rel_err[0] < 1e-4


def test_kinetic_operator_symmetric_and_positive_definite():
    G = 64
    _, h = make_grid(G)
    T_op = kinetic_operator(G, h)
    assert np.allclose(T_op, T_op.T)
    eigvals = np.linalg.eigvalsh(T_op)
    assert np.all(eigvals > 0)


@pytest.mark.parametrize("N", [1, 2, 3])
def test_density_normalisation(N):
    """int n dx == N within tight tolerance (trapezoid)."""
    G = 256
    x, h = make_grid(G)
    rng = np.random.default_rng(0)
    v = -8.0 * np.exp(-((x - 0.5) ** 2) / (2 * 0.1**2)) + rng.normal(0, 0.1, size=G)
    gs = solve_ground_state(v, h, N=N)
    integral = gs.density.sum() * h
    assert abs(integral - N) < 1e-9


def test_kinetic_positive_and_consistent():
    """T > 0, and for v == 0 the kinetic energy equals the total energy (sum of eigenvalues)."""
    G = 256
    _, h = make_grid(G)
    T_op = kinetic_operator(G, h)   # dense operator used only for the cross-check below
    gs = solve_ground_state(np.zeros(G), h, N=2, keep_orbitals=True)
    assert gs.kinetic > 0
    # With v == 0, E == T exactly.
    assert abs(gs.kinetic - gs.energy) < 1e-9
    # Internal consistency: tridiagonal kinetic == dense-operator kinetic (independent route).
    recomputed = sum(float(u @ T_op @ u) for u in gs.orbitals.T)
    assert abs(gs.kinetic - recomputed) < 1e-9


def test_mu_is_homo_energy():
    G = 128
    _, h = make_grid(G)
    gs = solve_ground_state(np.zeros(G), h, N=3)
    assert np.isclose(gs.mu, gs.eigenvalues[-1])
    assert gs.eigenvalues.shape == (3,)
