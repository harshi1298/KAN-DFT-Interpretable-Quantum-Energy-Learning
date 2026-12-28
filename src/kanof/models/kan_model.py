"""KAN regressor for T[n], wrapping ``pykan`` (Liu et al. 2024), pinned to the 0.2.8 API.

Input/target standardisation is applied with torch ops *outside* the pykan model but inside the
wrapper's forward path, so the functional derivative wrt the raw density flows through the chain
rule automatically. The wrapper also exposes the interpretability hooks used on the PCA-reduced
model: learned univariate edge functions, ``auto_symbolic`` and ``symbolic_formula``.

The wrapper builds the pykan width as ``[input_dim, *cfg.width]``; e.g. ``cfg.width=[1]`` gives a
single additive KAN layer ``input_dim -> 1`` (T = sum_i phi_i(input_i)).
"""

from __future__ import annotations

import tempfile

import numpy as np
import torch

from ..config import KANCfg
from ..train import ScaleStats, to_tensor


class KANRegressor:
    """sklearn-style wrapper around ``kan.KAN`` with baked standardisation."""

    def __init__(self, cfg: KANCfg, input_dim: int, seed: int = 1) -> None:
        self.cfg = cfg
        self.input_dim = input_dim
        self.seed = seed
        self.model_ = None
        self.stats_: ScaleStats | None = None
        self.history_: dict | None = None
        self._ckpt = tempfile.mkdtemp(prefix="kanckpt_")

    # -- internal tensors for the standardisation chain rule --
    def _x_mean(self) -> torch.Tensor:
        return to_tensor(self.stats_.x_mean)

    def _x_std(self) -> torch.Tensor:
        return to_tensor(self.stats_.x_std)

    def _standardize_x(self, X: np.ndarray) -> torch.Tensor:
        return (to_tensor(X) - self._x_mean()) / self._x_std()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> KANRegressor:
        from kan import KAN

        if X_val is None or y_val is None:
            X_val, y_val = X, y
        self.stats_ = ScaleStats.fit(X, y)
        s = self.stats_

        def zx(a: np.ndarray) -> torch.Tensor:
            return (to_tensor(a) - to_tensor(s.x_mean)) / to_tensor(s.x_std)

        def zy(a: np.ndarray) -> torch.Tensor:
            return ((to_tensor(a) - s.y_mean) / s.y_std).view(-1, 1)

        dataset = {
            "train_input": zx(X), "train_label": zy(y),
            "test_input": zx(X_val), "test_label": zy(y_val),
        }
        width = [self.input_dim, *self.cfg.width]
        torch.manual_seed(self.seed)
        self.model_ = KAN(
            width=width, grid=self.cfg.grid, k=self.cfg.k, seed=self.seed,
            device="cpu", auto_save=False, ckpt_path=self._ckpt,
        )
        self.history_ = self.model_.fit(
            dataset, opt="LBFGS", steps=self.cfg.steps, lamb=self.cfg.lamb,
        )
        return self

    def _forward_physical(self, x: torch.Tensor) -> torch.Tensor:
        """Map raw density tensor -> physical T (standardisation applied in-graph)."""
        z = (x - self._x_mean()) / self._x_std()
        out = self.model_(z)
        return out * self.stats_.y_std + self.stats_.y_mean

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None, "call fit() first"
        self.model_.save_act = False
        with torch.no_grad():
            return self._forward_physical(to_tensor(X)).cpu().numpy().ravel()

    def functional_derivative(self, X: np.ndarray) -> np.ndarray:
        """Return ``dT/dn_i`` (shape of ``X``) via autograd through the standardised forward."""
        assert self.model_ is not None, "call fit() first"
        self.model_.save_act = False
        x = to_tensor(X).clone().requires_grad_(True)
        out = self._forward_physical(x).sum()
        (grad,) = torch.autograd.grad(out, x)
        return grad.detach().cpu().numpy()

    @property
    def n_params(self) -> int:
        assert self.model_ is not None, "call fit() first"
        return int(sum(p.numel() for p in self.model_.parameters() if p.requires_grad))

    # ---------------------------------------------------------------------------------------------
    # Interpretability (used on the small PCA-reduced model)
    # ---------------------------------------------------------------------------------------------
    def edge_functions(self, X: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Sample each first-layer univariate edge function phi_i over the data.

        Runs a forward pass with activation caching on, then reads pykan's per-edge spline inputs
        (``spline_preacts``) and outputs (``spline_postacts``) for layer 0. Returns one
        ``(x_sorted, phi_sorted)`` pair per input dimension, in *standardised* input coordinates.
        """
        assert self.model_ is not None, "call fit() first"
        self.model_.save_act = True
        with torch.no_grad():
            _ = self.model_(self._standardize_x(X))
        pre = self.model_.spline_preacts[0].detach().cpu().numpy()   # (batch, out, in)
        post = self.model_.spline_postacts[0].detach().cpu().numpy()  # (batch, out, in)
        curves: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(pre.shape[2]):
            xi = pre[:, 0, i]
            yi = post[:, 0, i]
            order = np.argsort(xi)
            curves.append((xi[order], yi[order]))
        return curves

    def auto_symbolic(self, lib: tuple[str, ...]) -> None:
        """Fit symbolic operators to each edge (pykan ``auto_symbolic``)."""
        assert self.model_ is not None, "call fit() first"
        self.model_.auto_symbolic(lib=list(lib), verbose=0)

    def symbolic_formula(self):
        """Return the sympy expression for the (single) output after ``auto_symbolic``."""
        assert self.model_ is not None, "call fit() first"
        formulas, _ = self.model_.symbolic_formula()
        return formulas[0]
