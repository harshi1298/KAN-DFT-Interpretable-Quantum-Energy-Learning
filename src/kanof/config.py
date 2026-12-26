"""Frozen-dataclass configuration loaded from ``configs/default.yaml``.

A single :class:`Config` object is threaded through every module so that grid size, dataset
parameters, model hyperparameters, seeds and paths all live in one place. The ``fast`` profile
provides a tiny-but-identical code path for unit tests and CI.

Atomic units are used throughout the package (hbar = m_e = e = 1).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


# --------------------------------------------------------------------------------------------------
# Nested config sections
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GridCfg:
    G: int = 500
    x_min: float = 0.0
    x_max: float = 1.0


@dataclass(frozen=True)
class DataCfg:
    M: int = 2500
    N_values: tuple[int, ...] = (1, 2, 3)
    n_wells: int = 3
    depth_min: float = 1.0
    depth_max: float = 10.0
    width_min: float = 0.04
    width_max: float = 0.12
    center_min: float = 0.20
    center_max: float = 0.80
    n_train: int = 2000
    n_val: int = 250
    n_test: int = 250


@dataclass(frozen=True)
class FeaturesCfg:
    pca_k: int = 6


@dataclass(frozen=True)
class KRRCfg:
    alphas: tuple[float, ...] = (1e-9, 1e-7, 1e-5)
    gammas: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
    cv: int = 3


@dataclass(frozen=True)
class MLPCfg:
    hidden: tuple[int, ...] = (256, 128)
    lr: float = 1e-3
    weight_decay: float = 1e-6
    epochs: int = 400
    batch_size: int = 256
    patience: int = 40


@dataclass(frozen=True)
class KANCfg:
    width: tuple[int, ...] = (1,)
    grid: int = 5
    k: int = 3
    steps: int = 30
    lamb: float = 1e-4


@dataclass(frozen=True)
class ModelsCfg:
    krr: KRRCfg = field(default_factory=KRRCfg)
    mlp: MLPCfg = field(default_factory=MLPCfg)
    kan: KANCfg = field(default_factory=KANCfg)
    pca_mlp: MLPCfg = field(
        default_factory=lambda: MLPCfg(hidden=(64, 64), epochs=600, patience=60)
    )
    pca_kan: KANCfg = field(default_factory=lambda: KANCfg(grid=8, steps=80, lamb=1e-3))


@dataclass(frozen=True)
class BenchmarkCfg:
    learning_curve_sizes: tuple[int, ...] = (100, 250, 500, 1000, 2000)
    learning_curve_N: int = 1
    energy_scale: str = "std"


@dataclass(frozen=True)
class InterpretCfg:
    N: int = 2
    symbolic_lib: tuple[str, ...] = ("x", "x^2", "x^3", "exp", "log", "sqrt", "tanh", "sin", "abs")


@dataclass(frozen=True)
class DerivativeCfg:
    support_threshold: float = 1e-3


@dataclass(frozen=True)
class PathsCfg:
    data_dir: str = "data"
    results_dir: str = "results"
    figures_dir: str = "figures"


@dataclass(frozen=True)
class Config:
    """Top-level immutable configuration."""

    seed: int = 1234
    grid: GridCfg = field(default_factory=GridCfg)
    data: DataCfg = field(default_factory=DataCfg)
    features: FeaturesCfg = field(default_factory=FeaturesCfg)
    models: ModelsCfg = field(default_factory=ModelsCfg)
    benchmark: BenchmarkCfg = field(default_factory=BenchmarkCfg)
    interpret: InterpretCfg = field(default_factory=InterpretCfg)
    derivative: DerivativeCfg = field(default_factory=DerivativeCfg)
    paths: PathsCfg = field(default_factory=PathsCfg)
    profile: str = "default"

    @property
    def x_grid_step(self) -> float:
        """Uniform spacing h = (x_max - x_min) / (G + 1) for interior Dirichlet grids."""
        return (self.grid.x_max - self.grid.x_min) / (self.grid.G + 1)

    @classmethod
    def load(cls, path: str | Path | None = None, profile: str | None = None) -> Config:
        """Load configuration from YAML, optionally deep-merging a named profile (e.g. ``fast``)."""
        path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        with open(path, encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)
        profiles = {k: raw.pop(k) for k in ("fast",) if k in raw}
        if profile:
            override = profiles.get(profile)
            if override is None:
                raise KeyError(f"Unknown config profile: {profile!r}")
            raw = _deep_merge(raw, override)
            raw["profile"] = profile
        return _build(cls, raw)


# --------------------------------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------------------------------
# Maps config field names -> nested dataclass type. Field annotations are stringized (PEP 563),
# so we resolve nested types by name rather than by evaluating the annotation.
_NESTED_BY_NAME: dict[str, type] = {
    "grid": GridCfg,
    "data": DataCfg,
    "features": FeaturesCfg,
    "models": ModelsCfg,
    "benchmark": BenchmarkCfg,
    "interpret": InterpretCfg,
    "derivative": DerivativeCfg,
    "paths": PathsCfg,
    "krr": KRRCfg,
    "mlp": MLPCfg,
    "kan": KANCfg,
    "pca_mlp": MLPCfg,
    "pca_kan": KANCfg,
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _build(cls: type, data: Any) -> Any:
    """Construct a (possibly nested) frozen dataclass from a plain dict, coercing list -> tuple."""
    if not is_dataclass(cls):
        return data
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        nested = _NESTED_BY_NAME.get(f.name)
        if nested is not None and isinstance(value, dict):
            kwargs[f.name] = _build(nested, value)
        elif isinstance(value, list):
            kwargs[f.name] = tuple(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)
