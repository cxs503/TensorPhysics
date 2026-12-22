"""Arrhenius-type strain-rate sensitivity for Ih ice.

    edot = edot_0 * exp(-Q / (R T)) * (tau / tau_0)^n

Q: activation energy [J/mol];  n: stress exponent [-].
Literature anchors (Mair et al. 2002): Q ~ 100-140 kJ/mol, n ~ 2.5-3.5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_GAS = 8.314462618  # J/(mol K)


@dataclass(frozen=True)
class RateDependenceParams:
    Q: float        # activation energy [J/mol]
    n: float        # stress exponent [-]
    edot_0: float   # prefactor [1/s]
    tau_0: float    # reference stress [Pa]


def strain_rate(tau: float | np.ndarray,
                T: float,
                params: RateDependenceParams) -> float | np.ndarray:
    """edot(tau, T) = edot_0 exp(-Q/RT) (tau/tau_0)^n."""
    tau = np.asarray(tau, dtype=float)
    if np.any(tau < 0):
        raise ValueError("resolved shear stress must be >= 0")
    return (params.edot_0
            * np.exp(-params.Q / (R_GAS * T))
            * (tau / params.tau_0) ** params.n)


def calibrate_rate_params(edot_data: np.ndarray,
                          tau_data: np.ndarray,
                          T_data: np.ndarray,
                          edot_0: float,
                          tau_0: float) -> RateDependenceParams:
    """Calibrate (Q, n) from (edot, tau, T) data by linear regression.

    ln(edot/edot_0) = -Q/(R T) + n ln(tau/tau_0)
    """
    edot_data = np.asarray(edot_data, dtype=float)
    tau_data = np.asarray(tau_data, dtype=float)
    T_data = np.asarray(T_data, dtype=float)
    y = np.log(edot_data / edot_0)
    A = np.column_stack([-1.0 / (R_GAS * T_data),
                         np.log(tau_data / tau_0)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    Q = float(coef[0])
    n = float(coef[1])
    return RateDependenceParams(Q=Q, n=n, edot_0=edot_0, tau_0=tau_0)
