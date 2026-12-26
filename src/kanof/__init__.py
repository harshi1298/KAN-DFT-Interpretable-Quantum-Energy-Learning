"""kanof - KAN orbital-free kinetic-energy functionals (1D proof-of-concept).

Learn the non-interacting kinetic-energy functional T[n] for 1D model systems and benchmark a
Kolmogorov-Arnold Network honestly against an MLP and kernel ridge regression.

Atomic units are used throughout (hbar = m_e = e = 1).
"""

from __future__ import annotations

from .config import Config
from .seeding import make_rng, set_global_seed

__all__ = ["Config", "set_global_seed", "make_rng"]
__version__ = "0.1.0"
