"""PCA-reduced interpretable functional: KAN vs MLP on the top-k principal components.

Densities are highly low-dimensional, so projecting onto the top-``k`` PCA components and learning
``T`` from those coefficients gives a genuinely interpretable model. We compare a KAN and an MLP on
the *same* reduced features, extract the KAN's learned univariate edge functions, and attempt a
symbolic read-off with pykan's ``auto_symbolic`` / ``symbolic_formula``.

Edge functions are read out *before* ``auto_symbolic`` (which replaces splines by fitted symbolic
operators), so the plotted curves are the actual learned splines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sympy

from .config import Config
from .data import Dataset, Split
from .features import PCAReducer, energy_scale
from .models import KANRegressor, MLPRegressor


@dataclass
class InterpretResult:
    N: int
    pca_k: int
    explained_variance_ratio: list[float]
    kan_mae: float
    kan_mae_pct: float
    kan_n_params: int
    mlp_mae: float
    mlp_mae_pct: float
    mlp_n_params: int
    symbolic_formula: str
    edge_curves: list[dict] = field(default_factory=list)   # per-component {x, phi, evr}


def _round_expr(expr, sig: int = 3) -> str:
    """Round all floats in a sympy expression to ``sig`` significant figures and stringify."""
    try:
        rounded = expr.xreplace({n: round(float(n), sig) for n in expr.atoms(sympy.Float)})
        return str(rounded)
    except Exception:
        return str(expr)


def run_pca_interpretability(cfg: Config, ds: Dataset, split: Split) -> InterpretResult:
    """Fit PCA-KAN and PCA-MLP on the reduced features and extract interpretability artefacts."""
    k = cfg.features.pca_k
    ytr, yva, yte = ds.kinetic[split.train], ds.kinetic[split.val], ds.kinetic[split.test]
    scale = energy_scale(ds.kinetic, cfg.benchmark.energy_scale)

    pca = PCAReducer(k).fit(ds.density[split.train])
    Ztr = pca.transform(ds.density[split.train])
    Zva = pca.transform(ds.density[split.val])
    Zte = pca.transform(ds.density[split.test])

    # MLP on PCA coefficients
    mlp = MLPRegressor(cfg.models.pca_mlp, seed=cfg.seed).fit(Ztr, ytr, Zva, yva)
    mlp_mae = float(np.mean(np.abs(mlp.predict(Zte) - yte)))

    # KAN on PCA coefficients
    kan = KANRegressor(cfg.models.pca_kan, input_dim=k, seed=cfg.seed).fit(Ztr, ytr, Zva, yva)
    kan_mae = float(np.mean(np.abs(kan.predict(Zte) - yte)))

    # Edge functions (splines) BEFORE symbolic replacement.
    curves = kan.edge_functions(Ztr)
    edge_curves = [
        {"x": cx.tolist(), "phi": cy.tolist(), "evr": float(pca.explained_variance_ratio_[i])}
        for i, (cx, cy) in enumerate(curves)
    ]

    # Symbolic read-off (mutates the KAN into symbolic form).
    kan.auto_symbolic(cfg.interpret.symbolic_lib)
    formula = _round_expr(kan.symbolic_formula())

    return InterpretResult(
        N=ds.N, pca_k=k,
        explained_variance_ratio=[float(v) for v in pca.explained_variance_ratio_],
        kan_mae=kan_mae, kan_mae_pct=100 * kan_mae / scale, kan_n_params=kan.n_params,
        mlp_mae=mlp_mae, mlp_mae_pct=100 * mlp_mae / scale, mlp_n_params=mlp.n_params,
        symbolic_formula=formula, edge_curves=edge_curves,
    )
