"""Each regressor: fits on a tiny dataset, gives finite predictions, and (for the differentiable
models) an autograd functional derivative of the right shape."""

from __future__ import annotations

import numpy as np
import pytest

from kanof.data import make_split
from kanof.evaluate import mae, rmse
from kanof.features import PCAReducer
from kanof.models import KANRegressor, KRRRegressor, MLPRegressor


@pytest.fixture(scope="module")
def split_arrays(fast_cfg, fast_ds_n1):
    ds = fast_ds_n1
    sp = make_split(fast_cfg, N=1)
    return (ds.density[sp.train], ds.kinetic[sp.train],
            ds.density[sp.val], ds.kinetic[sp.val],
            ds.density[sp.test], ds.kinetic[sp.test])


def test_metrics_basic():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 5.0])
    assert mae(a, b) == pytest.approx(2 / 3)
    assert rmse(a, b) == pytest.approx(np.sqrt(4 / 3))


def test_krr_fits_and_predicts(fast_cfg, split_arrays):
    Xtr, ytr, Xva, yva, Xte, yte = split_arrays
    m = KRRRegressor(fast_cfg.models.krr, seed=fast_cfg.seed).fit(Xtr, ytr)
    pred = m.predict(Xte)
    assert pred.shape == yte.shape
    assert np.all(np.isfinite(pred))
    assert m.n_params == len(Xtr)
    assert "gamma" in m.best_params_


def test_mlp_fits_predicts_and_differentiates(fast_cfg, split_arrays):
    Xtr, ytr, Xva, yva, Xte, yte = split_arrays
    m = MLPRegressor(fast_cfg.models.mlp, seed=fast_cfg.seed).fit(Xtr, ytr, Xva, yva)
    pred = m.predict(Xte)
    assert pred.shape == yte.shape and np.all(np.isfinite(pred))
    assert np.all(np.isfinite(m.history_["train_loss"]))
    grad = m.functional_derivative(Xte[:4])
    assert grad.shape == Xte[:4].shape and np.all(np.isfinite(grad))
    assert m.n_params > 0


def test_kan_fits_predicts_and_differentiates(fast_cfg, split_arrays):
    Xtr, ytr, Xva, yva, Xte, yte = split_arrays
    m = KANRegressor(fast_cfg.models.kan, input_dim=Xtr.shape[1], seed=fast_cfg.seed)
    m.fit(Xtr, ytr, Xva, yva)
    pred = m.predict(Xte)
    assert pred.shape == yte.shape and np.all(np.isfinite(pred))
    grad = m.functional_derivative(Xte[:4])
    assert grad.shape == Xte[:4].shape and np.all(np.isfinite(grad))
    assert m.n_params > 0


def test_pca_kan_interpretability_artefacts(fast_cfg, split_arrays):
    Xtr, ytr, Xva, yva, Xte, yte = split_arrays
    k = fast_cfg.features.pca_k
    pca = PCAReducer(k).fit(Xtr)
    Ztr, Zva = pca.transform(Xtr), pca.transform(Xva)
    m = KANRegressor(fast_cfg.models.pca_kan, input_dim=k, seed=fast_cfg.seed)
    m.fit(Ztr, ytr, Zva, yva)
    curves = m.edge_functions(Ztr)
    assert len(curves) == k
    for cx, cy in curves:
        assert cx.shape == cy.shape and cx.ndim == 1
    m.auto_symbolic(fast_cfg.interpret.symbolic_lib)
    expr = m.symbolic_formula()
    assert expr is not None
