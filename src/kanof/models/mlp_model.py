"""MLP regressor for T[n] (PyTorch), with standardisation baked into the forward pass.

Because the input/target standardisation lives inside :class:`_MLPNet.forward`, an autograd gradient
of the prediction with respect to the raw density already equals the physical ``dT/dn_i`` -- no
manual chain rule is needed downstream (see :mod:`kanof.evaluate`).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..config import MLPCfg
from ..train import ScaleStats, buffers_from_stats, to_tensor, train_adam


class _MLPNet(nn.Module):
    """Fully-connected net mapping a raw density vector to physical kinetic energy ``T``."""

    def __init__(self, in_dim: int, hidden: tuple[int, ...], stats: ScaleStats) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        buffers_from_stats(self, stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.x_mean) / self.x_std
        out = self.net(z)  # standardised target
        return out * self.y_std + self.y_mean


class MLPRegressor:
    """sklearn-style wrapper around :class:`_MLPNet` with Adam training and early stopping."""

    def __init__(self, cfg: MLPCfg, seed: int = 0) -> None:
        self.cfg = cfg
        self.seed = seed
        self.net_: _MLPNet | None = None
        self.history_: dict[str, list[float]] | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> MLPRegressor:
        if X_val is None or y_val is None:
            X_val, y_val = X, y  # degenerate fallback (used only in tiny smoke tests)
        stats = ScaleStats.fit(X, y)
        torch.manual_seed(self.seed)
        self.net_ = _MLPNet(X.shape[1], tuple(self.cfg.hidden), stats)
        self.history_ = train_adam(
            self.net_, X, y, X_val, y_val,
            lr=self.cfg.lr, weight_decay=self.cfg.weight_decay, epochs=self.cfg.epochs,
            batch_size=self.cfg.batch_size, patience=self.cfg.patience, seed=self.seed,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.net_ is not None, "call fit() first"
        self.net_.eval()
        with torch.no_grad():
            return self.net_(to_tensor(X)).cpu().numpy().ravel()

    def functional_derivative(self, X: np.ndarray) -> np.ndarray:
        """Return ``dT/dn_i`` (shape of ``X``) via autograd through the standardised forward."""
        assert self.net_ is not None, "call fit() first"
        self.net_.eval()
        x = to_tensor(X).clone().requires_grad_(True)
        out = self.net_(x).sum()
        (grad,) = torch.autograd.grad(out, x)
        return grad.detach().cpu().numpy()

    @property
    def n_params(self) -> int:
        assert self.net_ is not None, "call fit() first"
        return int(sum(p.numel() for p in self.net_.net.parameters()))
