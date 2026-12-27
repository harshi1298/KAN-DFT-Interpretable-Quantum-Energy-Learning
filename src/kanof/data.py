"""Random 1D model systems -> (density, kinetic energy) dataset, with on-disk caching.

Each system has an external potential built from ``n_wells`` Gaussian wells with seeded random
depth / width / center (ranges in :class:`kanof.config.DataCfg`). We solve the non-interacting
ground state for ``N`` electrons and record the density ``n`` (input) and kinetic energy ``T``
(target), plus ``v``, ``mu``, ``E`` and the occupied eigenvalues for the functional-derivative
analysis. Datasets are fully regenerable from one seed and cached as compressed ``.npz``.

Per-system RNG streams are derived from ``(seed, N, system_index)`` so that system ``i`` is
independent of ``M`` -- this keeps learning-curve subsets and the train/val/test split stable.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .seeding import make_rng
from .solver import GroundState, make_grid, solve_ground_state

logger = logging.getLogger("kanof")


@dataclass(frozen=True)
class Dataset:
    """A materialised dataset for a fixed electron count ``N``."""

    N: int
    x: np.ndarray            # (G,) interior grid
    h: float                 # grid spacing
    density: np.ndarray      # (M, G) inputs n(x)
    kinetic: np.ndarray      # (M,)   targets T
    potential: np.ndarray    # (M, G) v(x)
    mu: np.ndarray           # (M,)   chemical potential (HOMO)
    energy: np.ndarray       # (M,)   total energy
    eigenvalues: np.ndarray  # (M, N) occupied orbital energies
    depths: np.ndarray       # (M, n_wells)
    widths: np.ndarray       # (M, n_wells)
    centers: np.ndarray      # (M, n_wells)

    @property
    def M(self) -> int:
        return self.kinetic.shape[0]

    @property
    def G(self) -> int:
        return self.x.shape[0]


def gaussian_wells_potential(
    x: np.ndarray, depths: np.ndarray, widths: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Return ``v(x) = -sum_w depth_w * exp(-(x - center_w)^2 / (2 width_w^2))``."""
    x = x[:, None]                       # (G, 1)
    a = depths[None, :]                  # (1, W)
    b = widths[None, :]
    c = centers[None, :]
    wells = a * np.exp(-((x - c) ** 2) / (2.0 * b**2))  # (G, W)
    return -wells.sum(axis=1)


def _draw_wells(cfg: Config, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw (depths, widths, centers) for one system from the configured uniform ranges."""
    d = cfg.data
    depths = rng.uniform(d.depth_min, d.depth_max, size=d.n_wells)
    widths = rng.uniform(d.width_min, d.width_max, size=d.n_wells)
    centers = rng.uniform(d.center_min, d.center_max, size=d.n_wells)
    return depths, widths, centers


def generate_system(
    cfg: Config, N: int, index: int, x: np.ndarray, h: float
) -> tuple[GroundState, np.ndarray, np.ndarray, np.ndarray]:
    """Generate and solve a single system; returns the ground state and its well parameters."""
    rng = make_rng(cfg.seed, N, index)
    depths, widths, centers = _draw_wells(cfg, rng)
    v = gaussian_wells_potential(x, depths, widths, centers)
    gs = solve_ground_state(v, h, N=N)
    return gs, depths, widths, centers


def generate_dataset(cfg: Config, N: int) -> Dataset:
    """Generate the full ``M``-system dataset for electron count ``N`` (no caching)."""
    G, M = cfg.grid.G, cfg.data.M
    x, h = make_grid(G, cfg.grid.x_min, cfg.grid.x_max)

    density = np.empty((M, G), dtype=np.float64)
    potential = np.empty((M, G), dtype=np.float64)
    kinetic = np.empty(M, dtype=np.float64)
    mu = np.empty(M, dtype=np.float64)
    energy = np.empty(M, dtype=np.float64)
    eigenvalues = np.empty((M, N), dtype=np.float64)
    depths = np.empty((M, cfg.data.n_wells), dtype=np.float64)
    widths = np.empty((M, cfg.data.n_wells), dtype=np.float64)
    centers = np.empty((M, cfg.data.n_wells), dtype=np.float64)

    for i in range(M):
        gs, d, w, c = generate_system(cfg, N, i, x, h)
        density[i] = gs.density
        potential[i] = gs.potential
        kinetic[i] = gs.kinetic
        mu[i] = gs.mu
        energy[i] = gs.energy
        eigenvalues[i] = gs.eigenvalues
        depths[i], widths[i], centers[i] = d, w, c

    ds = Dataset(
        N=N, x=x, h=h, density=density, kinetic=kinetic, potential=potential, mu=mu,
        energy=energy, eigenvalues=eigenvalues, depths=depths, widths=widths, centers=centers,
    )
    _check_inside_box(ds)
    return ds


def _check_inside_box(ds: Dataset, edge_frac: float = 0.05, min_inside: float = 0.9) -> None:
    """Log a warning if a significant fraction of the density piles up near the walls."""
    G = ds.G
    edge = max(1, int(edge_frac * G))
    total = ds.density.sum(axis=1)
    inside = ds.density[:, edge:-edge].sum(axis=1)
    frac_inside = (inside / np.clip(total, 1e-12, None)).mean()
    if frac_inside < min_inside:
        logger.warning(
            "Mean density fraction inside central %.0f%% of box is %.3f (< %.2f); "
            "consider tightening well-center ranges.", 100 * (1 - 2 * edge_frac), frac_inside,
            min_inside,
        )


# --------------------------------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------------------------------
def _dataset_hash(cfg: Config, N: int) -> str:
    d = cfg.data
    key = (
        f"seed={cfg.seed}|G={cfg.grid.G}|xmin={cfg.grid.x_min}|xmax={cfg.grid.x_max}|"
        f"N={N}|M={d.M}|wells={d.n_wells}|depth=[{d.depth_min},{d.depth_max}]|"
        f"width=[{d.width_min},{d.width_max}]|center=[{d.center_min},{d.center_max}]"
    )
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def dataset_path(cfg: Config, N: int) -> Path:
    """Cache path for the dataset of electron count ``N`` (keyed by a hash of generating params)."""
    name = f"dataset_N{N}_G{cfg.grid.G}_M{cfg.data.M}_{_dataset_hash(cfg, N)}.npz"
    return Path(cfg.paths.data_dir) / name


def save_dataset(ds: Dataset, path: Path) -> None:
    """Persist a dataset to compressed ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, N=ds.N, x=ds.x, h=ds.h, density=ds.density, kinetic=ds.kinetic,
        potential=ds.potential, mu=ds.mu, energy=ds.energy, eigenvalues=ds.eigenvalues,
        depths=ds.depths, widths=ds.widths, centers=ds.centers,
    )


def load_dataset(path: Path) -> Dataset:
    """Load a dataset previously written by :func:`save_dataset`."""
    with np.load(path) as z:
        return Dataset(
            N=int(z["N"]), x=z["x"], h=float(z["h"]), density=z["density"], kinetic=z["kinetic"],
            potential=z["potential"], mu=z["mu"], energy=z["energy"], eigenvalues=z["eigenvalues"],
            depths=z["depths"], widths=z["widths"], centers=z["centers"],
        )


def load_or_generate(cfg: Config, N: int, *, regenerate: bool = False) -> Dataset:
    """Load the cached dataset for ``N`` if present, otherwise generate and cache it."""
    path = dataset_path(cfg, N)
    if path.exists() and not regenerate:
        logger.info("loading cached dataset N=%d from %s", N, path)
        return load_dataset(path)
    logger.info("generating dataset N=%d (M=%d, G=%d)", N, cfg.data.M, cfg.grid.G)
    ds = generate_dataset(cfg, N)
    save_dataset(ds, path)
    return ds


# --------------------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Split:
    """Index arrays for a single train/val/test partition (reused across all models)."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def make_split(cfg: Config, N: int) -> Split:
    """Deterministic train/val/test index split for dataset ``N`` (same seed -> same split)."""
    d = cfg.data
    need = d.n_train + d.n_val + d.n_test
    if need > d.M:
        raise ValueError(f"n_train+n_val+n_test={need} exceeds M={d.M}")
    perm = make_rng(cfg.seed, N, 10_007).permutation(d.M)
    train = np.sort(perm[: d.n_train])
    val = np.sort(perm[d.n_train : d.n_train + d.n_val])
    test = np.sort(perm[d.n_train + d.n_val : need])
    return Split(train=train, val=val, test=test)
