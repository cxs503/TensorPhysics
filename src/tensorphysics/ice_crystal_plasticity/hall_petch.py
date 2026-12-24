"""Hall-Petch grain-size law for Ih ice.

    sigma_y(d) = sigma_0 + k * d^(-1/2)

d in metres, stresses in Pa.  Literature anchor (Schulson 1999):
k ~ 0.05-0.15 MPa m^1/2, mid 0.10 MPa m^1/2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HallPetchParams:
    sigma_0: float   # intrinsic strength [Pa]
    k: float         # Hall-Petch slope [Pa m^1/2]


def hall_petch_yield(d: float | np.ndarray,
                     params: HallPetchParams) -> float | np.ndarray:
    """sigma_y = sigma_0 + k d^(-1/2); d in m, result in Pa."""
    d = np.asarray(d, dtype=float)
    if np.any(d <= 0):
        raise ValueError("grain size d must be positive (metres)")
    return params.sigma_0 + params.k / np.sqrt(d)


def fit_hall_petch(d: np.ndarray,
                   sigma_y: np.ndarray) -> HallPetchParams:
    """Least-squares fit of (sigma_0, k) from (d, sigma_y) data."""
    d = np.asarray(d, dtype=float)
    sigma_y = np.asarray(sigma_y, dtype=float)
    x = 1.0 / np.sqrt(d)
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, sigma_y, rcond=None)
    return HallPetchParams(sigma_0=float(coef[0]), k=float(coef[1]))
