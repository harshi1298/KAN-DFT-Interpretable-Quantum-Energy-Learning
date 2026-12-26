r"""1D finite-difference Schrodinger solver (atomic units: hbar = m_e = e = 1).

We solve non-interacting spinless fermions in a hard-wall box ``x in [0, 1]`` with Dirichlet
boundary conditions ``psi(0) = psi(1) = 0``. The kinetic operator is the standard 3-point second
difference

.. math::

    \hat T = -\tfrac{1}{2}\frac{d^2}{dx^2}
          \;\approx\; -\frac{1}{2 h^2}\,\mathrm{tridiag}(1, -2, 1),

on a uniform grid of ``G`` interior points ``x_j = j h``, ``j = 1..G``, ``h = 1/(G+1)``.

Working with the Euclidean-normalised eigenvectors ``u_i`` returned by ``scipy.linalg.eigh``
(``sum_j u_{ij}^2 = 1``), the *continuum*-normalised orbital is ``psi_i = u_i / sqrt(h)`` so that
``int psi_i^2 dx = h sum_j psi_{ij}^2 = 1`` (trapezoid; the wall values vanish). Two identities make
the bookkeeping clean and h-factor free:

* density          ``n(x_j) = sum_{i<N} psi_{ij}^2 = (1/h) sum_{i<N} u_{ij}^2``  (so ``int n = N``)
* orbital kinetic  ``<psi_i| T |psi_i> = u_i^T T_op u_i``  (the continuum value, no extra ``h``)

The total kinetic energy is therefore ``T = sum_{i<N} u_i^T T_op u_i`` -- computed *directly from
the orbitals*, never as ``eigenvalue - potential`` -- so ``T`` is unambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg


@dataclass(frozen=True)
class GroundState:
    """Result of occupying the ``N`` lowest orbitals of a 1D system.

    Attributes
    ----------
    density : np.ndarray, shape (G,)
        Continuum electron density ``n(x_j)``, normalised so ``int n dx = N`` (trapezoid).
    kinetic : float
        Total non-interacting kinetic energy ``T = sum_{i<N} <psi_i| -1/2 d^2/dx^2 |psi_i>``.
    energy : float
        Total energy ``E = sum_{i<N} eps_i``.
    eigenvalues : np.ndarray, shape (N,)
        Occupied orbital energies ``eps_i`` (ascending).
    mu : float
        Chemical potential, taken as the HOMO energy ``eps_{N-1}``.
    potential : np.ndarray, shape (G,)
        External potential ``v(x_j)`` sampled on the interior grid.
    orbitals : np.ndarray, shape (G, N) or None
        Euclidean-normalised eigenvectors ``u_i`` (columns), kept only when requested.
    """

    density: np.ndarray
    kinetic: float
    energy: float
    eigenvalues: np.ndarray
    mu: float
    potential: np.ndarray
    orbitals: np.ndarray | None = None


def make_grid(G: int, x_min: float = 0.0, x_max: float = 1.0) -> tuple[np.ndarray, float]:
    """Return the interior grid ``x_j`` (length ``G``) and spacing ``h = (x_max-x_min)/(G+1)``."""
    h = (x_max - x_min) / (G + 1)
    x = x_min + h * np.arange(1, G + 1, dtype=np.float64)
    return x, h


def kinetic_operator(G: int, h: float) -> np.ndarray:
    """Dense ``G x G`` kinetic-energy matrix ``-1/2 d^2/dx^2`` with Dirichlet BCs.

    Uses the 3-point second difference. Returned as a dense symmetric array because the systems are
    small (``G ~ 500``) and ``scipy.linalg.eigh`` is fastest on dense input here.
    """
    main = np.full(G, 2.0)
    off = np.full(G - 1, -1.0)
    second_diff = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    return 0.5 / (h * h) * second_diff


def quadrature_weights(G: int, h: float) -> np.ndarray:
    """Trapezoid quadrature weights on the interior grid (all equal to ``h``).

    The wall points carry weight ``h/2`` but their function values are zero, so the interior weights
    are simply ``h``. Exposed because the functional-derivative gauge divides autograd gradients by
    these weights (see ``kanof.evaluate``).
    """
    return np.full(G, h, dtype=np.float64)


def apply_kinetic(u: np.ndarray, h: float) -> np.ndarray:
    """Apply the tridiagonal kinetic operator ``-1/2 d^2/dx^2`` to columns of ``u`` (Dirichlet BCs).

    ``(T_op u)_j = (1/h^2) u_j - (1/(2 h^2)) (u_{j-1} + u_{j+1})`` with ``u`` vanishing past the
    walls. Avoids ever forming the dense ``G x G`` matrix.
    """
    inv_h2 = 1.0 / (h * h)
    up = np.zeros_like(u)
    down = np.zeros_like(u)
    up[:-1] = u[1:]      # u_{j+1}
    down[1:] = u[:-1]    # u_{j-1}
    return inv_h2 * u - 0.5 * inv_h2 * (up + down)


def solve_ground_state(
    potential: np.ndarray,
    h: float,
    N: int = 1,
    *,
    keep_orbitals: bool = False,
) -> GroundState:
    """Occupy the ``N`` lowest orbitals for a given external potential.

    The Hamiltonian ``H = -1/2 d^2/dx^2 + diag(v)`` is symmetric *tridiagonal*, so the lowest ``N``
    eigenpairs are obtained with :func:`scipy.linalg.eigh_tridiagonal` (far faster than dense
    ``eigh`` -- this is what keeps full dataset generation within the CPU budget).

    Parameters
    ----------
    potential : np.ndarray, shape (G,)
        External potential sampled on the interior grid.
    h : float
        Grid spacing.
    N : int
        Number of occupied (lowest) orbitals.
    keep_orbitals : bool
        If True, store the Euclidean-normalised eigenvectors on the result.

    Returns
    -------
    GroundState
    """
    G = potential.shape[0]
    if N < 1 or N > G:
        raise ValueError(f"N must be in [1, G]; got N={N}, G={G}")
    inv_h2 = 1.0 / (h * h)
    diag = inv_h2 + potential                       # kinetic diagonal 1/h^2 + v
    offdiag = np.full(G - 1, -0.5 * inv_h2)          # kinetic off-diagonal -1/(2 h^2)
    eps, u = scipy.linalg.eigh_tridiagonal(
        diag, offdiag, select="i", select_range=(0, N - 1)
    )
    eps = np.ascontiguousarray(eps, dtype=np.float64)
    u = np.ascontiguousarray(u, dtype=np.float64)   # shape (G, N), Euclidean-normalised

    # Density: n_j = (1/h) sum_i u_{ij}^2  ->  int n dx = N.
    density = (u**2).sum(axis=1) / h
    # Kinetic energy directly from orbitals: T = sum_i u_i^T T_op u_i (continuum value).
    kinetic = float(np.sum(u * apply_kinetic(u, h)))
    energy = float(eps.sum())
    mu = float(eps[-1])  # HOMO

    return GroundState(
        density=density,
        kinetic=kinetic,
        energy=energy,
        eigenvalues=eps,
        mu=mu,
        potential=np.ascontiguousarray(potential, dtype=np.float64),
        orbitals=u if keep_orbitals else None,
    )


def analytic_box_levels(n: np.ndarray | int, length: float = 1.0) -> np.ndarray:
    """Exact infinite-square-well energies ``E_n = n^2 pi^2 / (2 L^2)`` (atomic units).

    For the unit box (``L = 1``) this is ``E_n = n^2 pi^2 / 2``; used by the headline solver test.
    """
    n_arr = np.atleast_1d(np.asarray(n, dtype=np.float64))
    return (n_arr**2) * (np.pi**2) / (2.0 * length**2)
