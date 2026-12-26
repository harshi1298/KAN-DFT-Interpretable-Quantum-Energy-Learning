"""Shared pytest fixtures (tiny `fast` profile so the suite runs in seconds)."""

from __future__ import annotations

import pytest

from kanof import Config, set_global_seed
from kanof.data import generate_dataset


@pytest.fixture(scope="session")
def fast_cfg() -> Config:
    cfg = Config.load(profile="fast")
    set_global_seed(cfg.seed)
    return cfg


@pytest.fixture(scope="session")
def fast_ds_n1(fast_cfg: Config):
    """A small N=1 dataset generated in-memory (not cached to disk)."""
    return generate_dataset(fast_cfg, N=1)
