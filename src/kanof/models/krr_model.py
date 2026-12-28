"""Kernel ridge regression for T[n] -- the original Snyder et al. (2012) baseline.

Gaussian (RBF) kernel on the raw density vectors. The length scale is grid-searched around the
classic median-distance heuristic so the gamma grid is meaningful independent of ``G``; the ridge
regularisation ``alpha`` is searched jointly. The target mean is removed before fitting (KernelRidge
does not center ``y``) and added back at predict time.
"""

from __future__ import annotations

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import GridSearchCV

from ..config import KRRCfg


def median_gamma(X: np.ndarray, seed: int = 0, max_points: int = 300) -> float:
    """RBF ``gamma = 1 / (2 * median squared pairwise distance)`` from a random subsample."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.choice(n, size=min(max_points, n), replace=False)
    d = pairwise_distances(X[idx], metric="euclidean")
    sq = d[np.triu_indices_from(d, k=1)] ** 2
    med = float(np.median(sq))
    return 1.0 / (2.0 * med) if med > 0 else 1.0


class KRRRegressor:
    """RBF kernel ridge regression with a small CV grid over (alpha, gamma)."""

    def __init__(self, cfg: KRRCfg, seed: int = 0) -> None:
        self.cfg = cfg
        self.seed = seed
        self.search_: GridSearchCV | None = None
        self.y_mean_: float = 0.0
        self.gamma_ref_: float = 1.0
        self.n_train_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> KRRRegressor:
        # X_val/y_val unused: KRR selects hyperparameters by internal cross-validation.
        self.n_train_ = X.shape[0]
        self.y_mean_ = float(y.mean())
        self.gamma_ref_ = median_gamma(X, seed=self.seed)
        param_grid = {
            "alpha": list(self.cfg.alphas),
            "gamma": [m * self.gamma_ref_ for m in self.cfg.gammas],
        }
        cv = min(self.cfg.cv, self.n_train_)
        self.search_ = GridSearchCV(
            KernelRidge(kernel="rbf"), param_grid, cv=cv,
            scoring="neg_mean_absolute_error", n_jobs=-1,
        )
        self.search_.fit(X, y - self.y_mean_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.search_ is not None, "call fit() first"
        return self.search_.predict(X) + self.y_mean_

    @property
    def best_params_(self) -> dict:
        assert self.search_ is not None, "call fit() first"
        return dict(self.search_.best_params_)

    @property
    def n_params(self) -> int:
        """KRR is nonparametric; report the number of kernel coefficients (= #training points)."""
        return self.n_train_
