"""Feature transforms: input standardisation, PCA reduction, and the energy scale.

* :class:`Standardizer` -- per-feature mean/std normalisation (used by the MLP and KAN so their
  inputs are O(1); the model wrappers keep the mean/scale so the functional derivative wrt the raw
  density stays correct via the chain rule).
* :class:`PCAReducer` -- top-``k`` principal components of the (centered) densities, fit on the
  training set only. The reduced coefficients feed the interpretable PCA-KAN / PCA-MLP models.
* :func:`energy_scale` -- the reference scale used to report errors as a percentage.

PCA is implemented directly with a SVD (rather than via sklearn) so the sign convention and the
fit-on-train-only contract are explicit and version-independent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Standardizer:
    """Per-feature standardisation ``z = (x - mean) / scale`` (scale floored away from zero)."""

    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    eps: float = 1e-8

    def fit(self, X: np.ndarray) -> Standardizer:
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_ = np.where(self.scale_ < self.eps, 1.0, self.scale_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.scale_ + self.mean_


@dataclass
class PCAReducer:
    """Top-``k`` PCA of centered data via SVD; fit on training data only.

    Attributes set by :meth:`fit`: ``mean_`` (G,), ``components_`` (k, G),
    ``singular_values_`` (k,), ``explained_variance_ratio_`` (k,).
    """

    k: int
    mean_: np.ndarray | None = None
    components_: np.ndarray | None = None
    singular_values_: np.ndarray | None = None
    explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> PCAReducer:
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # Economy SVD: Xc = U S Vt, principal axes are rows of Vt.
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        # Deterministic sign convention: largest-magnitude entry of each component is positive.
        signs = np.sign(vt[np.arange(vt.shape[0]), np.argmax(np.abs(vt), axis=1)])
        signs[signs == 0] = 1.0
        vt = vt * signs[:, None]
        total_var = (s**2).sum()
        self.components_ = vt[: self.k]
        self.singular_values_ = s[: self.k]
        self.explained_variance_ratio_ = (s[: self.k] ** 2) / total_var
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.components_ + self.mean_


def energy_scale(T: np.ndarray, kind: str = "std") -> float:
    """Reference energy scale for reporting errors as a percentage.

    ``kind='std'`` returns the standard deviation of ``T`` over the dataset; ``kind='range'``
    returns ``max(T) - min(T)``.
    """
    if kind == "std":
        return float(np.std(T))
    if kind == "range":
        return float(np.ptp(T))
    raise ValueError(f"unknown energy-scale kind: {kind!r}")
