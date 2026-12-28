"""Metrics, accuracy benchmark, learning curve, and functional-derivative evaluation.

All errors are reported in Hartree and as a percentage of the *energy scale* (std of T over the
dataset). The functional-derivative section converts autograd gradients ``dT/dn_i`` to the continuum
``delta T / delta n(x_i) = (dT/dn_i) / w_i`` (quadrature weights ``w_i = h``) and compares against
the exact non-interacting Euler reference ``mu - v(x)`` on the support, after removing the additive
gauge constant (the derivative is only defined up to a constant under N-conservation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .data import Dataset, Split
from .features import energy_scale
from .models import KANRegressor, KRRRegressor, MLPRegressor
from .solver import quadrature_weights


# --------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------
def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - true)))


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - true) ** 2)))


@dataclass
class ModelAccuracy:
    name: str
    mae: float
    rmse: float
    mae_pct: float        # % of energy scale
    rmse_pct: float
    n_params: int
    train_time_s: float
    note: str = ""


def _split_arrays(ds: Dataset, split: Split) -> tuple[np.ndarray, ...]:
    return (
        ds.density[split.train], ds.kinetic[split.train],
        ds.density[split.val], ds.kinetic[split.val],
        ds.density[split.test], ds.kinetic[split.test],
    )


def build_model(name: str, cfg: Config, input_dim: int):
    """Factory for the three regressors by short name (``krr`` / ``mlp`` / ``kan``)."""
    if name == "krr":
        return KRRRegressor(cfg.models.krr, seed=cfg.seed)
    if name == "mlp":
        return MLPRegressor(cfg.models.mlp, seed=cfg.seed)
    if name == "kan":
        return KANRegressor(cfg.models.kan, input_dim=input_dim, seed=cfg.seed)
    raise ValueError(f"unknown model name: {name!r}")


def run_accuracy(
    cfg: Config, ds: Dataset, split: Split, models: tuple[str, ...] = ("krr", "mlp", "kan")
) -> tuple[dict[str, ModelAccuracy], dict[str, object]]:
    """Fit each model on the full-density training set and score on the held-out test set.

    Returns ``(accuracy_by_name, fitted_model_by_name)`` so callers (e.g. the functional-derivative
    stage) can reuse the trained models rather than refitting.
    """
    Xtr, ytr, Xva, yva, Xte, yte = _split_arrays(ds, split)
    scale = energy_scale(ds.kinetic, cfg.benchmark.energy_scale)
    out: dict[str, ModelAccuracy] = {}
    fitted: dict[str, object] = {}
    for name in models:
        model = build_model(name, cfg, input_dim=ds.G)
        t0 = time.time()
        model.fit(Xtr, ytr, Xva, yva)
        dt = time.time() - t0
        pred = model.predict(Xte)
        note = f"best={model.best_params_}" if name == "krr" else ""
        out[name] = ModelAccuracy(
            name=name, mae=mae(pred, yte), rmse=rmse(pred, yte),
            mae_pct=100 * mae(pred, yte) / scale, rmse_pct=100 * rmse(pred, yte) / scale,
            n_params=model.n_params, train_time_s=dt, note=note,
        )
        fitted[name] = model
    return out, fitted


def run_learning_curve(
    cfg: Config,
    ds: Dataset,
    split: Split,
    models: tuple[str, ...] = ("krr", "mlp", "kan"),
    full_size_mae: dict[str, float] | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """Test MAE vs #training samples for each model (subsamples a prefix of the train split).

    If ``full_size_mae`` is given, the largest size (== full train set) reuses those measured test
    MAEs instead of refitting -- it is the identical fit already done by the accuracy stage.
    """
    _, _, Xva, yva, Xte, yte = _split_arrays(ds, split)
    n_full = len(split.train)
    curves: dict[str, list[tuple[int, float]]] = {m: [] for m in models}
    for size in cfg.benchmark.learning_curve_sizes:
        if size > n_full:
            continue
        for name in models:
            if size == n_full and full_size_mae and name in full_size_mae:
                curves[name].append((size, full_size_mae[name]))
                continue
            idx = split.train[:size]
            model = build_model(name, cfg, input_dim=ds.G)
            model.fit(ds.density[idx], ds.kinetic[idx], Xva, yva)
            curves[name].append((size, mae(model.predict(Xte), yte)))
    return curves


# --------------------------------------------------------------------------------------------------
# Functional derivative vs the Euler reference
# --------------------------------------------------------------------------------------------------
@dataclass
class DerivativeResult:
    name: str
    support_mae: float          # gauge-aligned MAE of delta T / delta n vs (mu - v) on support
    roughness: float            # RMS discrete curvature of the predicted derivative on support
    sample: dict = field(default_factory=dict)   # one representative system for plotting


def _support_mask(n: np.ndarray, threshold: float) -> np.ndarray:
    return n > threshold * n.max()


def _roughness(curve: np.ndarray) -> float:
    """RMS of the discrete second difference (a curvature / smoothness proxy; lower = smoother)."""
    if curve.size < 3:
        return 0.0
    d2 = curve[2:] - 2 * curve[1:-1] + curve[:-2]
    return float(np.sqrt(np.mean(d2**2)))


def evaluate_functional_derivative(
    model, ds: Dataset, split: Split, cfg: Config, *, max_systems: int = 200
) -> DerivativeResult:
    """Compare a model's continuum functional derivative to ``mu - v`` on the support.

    Parameters
    ----------
    model : object with ``functional_derivative(X) -> dT/dn_i`` (MLP or KAN).
    """
    thr = cfg.derivative.support_threshold
    test_idx = split.test[:max_systems]
    X = ds.density[test_idx]
    grad = model.functional_derivative(X)          # dT/dn_i
    w = quadrature_weights(ds.G, ds.h)             # trapezoid weights w_i = h
    deriv = grad / w                               # continuum delta T/delta n(x_i) = (dT/dn_i)/w_i
    ref = ds.mu[test_idx][:, None] - ds.potential[test_idx]   # mu - v(x)

    maes, roughs, aligned_all, masks = [], [], [], []
    for b in range(len(test_idx)):
        mask = _support_mask(ds.density[test_idx[b]], thr)
        d, r = deriv[b], ref[b]
        offset = float(np.mean(d[mask] - r[mask]))   # gauge alignment (additive constant)
        aligned = d - offset
        sup = np.where(mask)[0]
        sl = slice(sup[0], sup[-1] + 1)              # contiguous support span for curvature
        maes.append(float(np.mean(np.abs(aligned[mask] - r[mask]))))
        roughs.append(_roughness(aligned[sl]))
        aligned_all.append(aligned)
        masks.append(mask)

    # Representative system for plotting: the one whose support MAE is the median.
    rep = int(np.argsort(maes)[len(maes) // 2])
    sample = {
        "x": ds.x.tolist(),
        "pred": aligned_all[rep].tolist(),
        "ref": ref[rep].tolist(),
        "mask": masks[rep].tolist(),
        "density": ds.density[test_idx[rep]].tolist(),
    }
    return DerivativeResult(
        name=getattr(model, "name", model.__class__.__name__),
        support_mae=float(np.mean(maes)), roughness=float(np.mean(roughs)), sample=sample,
    )
