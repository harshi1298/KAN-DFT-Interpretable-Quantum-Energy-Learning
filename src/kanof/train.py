"""Shared training utilities: tensor conversion, scaling stats, and a generic Adam loop.

The torch models (MLP, and the standardisation wrapper around pykan's KAN) bake input/target
standardisation *into* the forward pass so that an autograd gradient taken with respect to the raw
density already includes the chain-rule factors -- the functional-derivative code never has to undo
the scaling by hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """Convert a numpy array to a contiguous float32 CPU tensor."""
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


@dataclass(frozen=True)
class ScaleStats:
    """Mean/std standardisation statistics for inputs (per-feature) and target (scalar)."""

    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> ScaleStats:
        x_std = X.std(axis=0)
        x_std = np.where(x_std < eps, 1.0, x_std)
        y_std = float(y.std())
        y_std = y_std if y_std > eps else 1.0
        return cls(x_mean=X.mean(axis=0), x_std=x_std, y_mean=float(y.mean()), y_std=y_std)


def buffers_from_stats(module: nn.Module, stats: ScaleStats) -> None:
    """Register standardisation statistics as (non-trainable) buffers on ``module``."""
    module.register_buffer("x_mean", to_tensor(stats.x_mean))
    module.register_buffer("x_std", to_tensor(stats.x_std))
    module.register_buffer("y_mean", torch.tensor(stats.y_mean, dtype=torch.float32))
    module.register_buffer("y_std", torch.tensor(stats.y_std, dtype=torch.float32))


def train_adam(
    net: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    patience: int,
    seed: int,
) -> dict[str, list[float]]:
    """Train ``net`` (raw density -> physical T) with Adam + early stopping on validation MAE.

    The network is expected to output physical-unit predictions (standardisation baked in). Returns
    a small history dict and leaves ``net`` holding the best (lowest val-MAE) weights.
    """
    torch.manual_seed(seed)
    Xt, yt = to_tensor(X), to_tensor(y).view(-1, 1)
    Xv, yv = to_tensor(X_val), to_tensor(y_val).view(-1, 1)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    n = Xt.shape[0]
    bs = min(batch_size, n)

    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    history: dict[str, list[float]] = {"train_loss": [], "val_mae": []}
    epochs_no_improve = 0
    gen = torch.Generator().manual_seed(seed)

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=gen)
        epoch_loss = 0.0
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            opt.zero_grad()
            pred = net(Xt[idx])
            loss = loss_fn(pred, yt[idx])
            loss.backward()
            opt.step()
            epoch_loss += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            val_mae = float((net(Xv) - yv).abs().mean())
        history["train_loss"].append(epoch_loss / n)
        history["val_mae"].append(val_mae)
        if val_mae < best_val - 1e-12:
            best_val = val_mae
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return history
