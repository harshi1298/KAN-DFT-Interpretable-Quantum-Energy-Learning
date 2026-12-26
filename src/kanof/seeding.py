"""Global seeding utility for fully deterministic runs.

Seeds Python's ``random``, NumPy and PyTorch (CPU), enables deterministic torch algorithms, and
returns the seed so callers can log it. Determinism of the dataset generator is enforced by a unit
test (see ``tests/test_reproducibility.py``).
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger("kanof")


def set_global_seed(seed: int, *, deterministic_torch: bool = True) -> int:
    """Seed all RNGs used in the project and (optionally) force deterministic torch kernels.

    Parameters
    ----------
    seed : int
        The seed applied to ``random``, ``numpy`` and ``torch``.
    deterministic_torch : bool, optional
        If True, disable cuDNN benchmarking and request deterministic algorithms. Has no downside
        on CPU (the project runs CPU-only) and makes MLP/KAN training reproducible.

    Returns
    -------
    int
        The seed that was set (echoed for logging convenience).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic_torch:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Best-effort: older/newer torch differ in available knobs; never fail on this.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError):  # pragma: no cover - version dependent
            pass
    logger.info("global seed set to %d", seed)
    return seed


def child_seed(base_seed: int, *tags: int) -> int:
    """Derive a stable, well-mixed child seed from a base seed and integer tags.

    Useful for giving each system / model / split its own reproducible RNG stream without coupling
    them to draw order. Uses NumPy's SeedSequence so streams are statistically independent.
    """
    spawn = np.random.SeedSequence([int(base_seed), *[int(t) for t in tags]])
    return int(spawn.generate_state(1)[0])


def make_rng(base_seed: int, *tags: int) -> np.random.Generator:
    """Return a ``numpy.random.Generator`` seeded from ``child_seed(base_seed, *tags)``."""
    return np.random.default_rng(child_seed(base_seed, *tags))
