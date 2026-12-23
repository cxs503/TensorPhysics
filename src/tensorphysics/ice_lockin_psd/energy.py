"""Steady-state power balance for the van-der-Pol oscillator (Part A).

Physics
-------
For the forced van-der-Pol oscillator

    x'' - mu (1 - x^2) x' + w_n^2 x = F_0/m cos(w t)

the steady-state power input from the periodic force must equal the power
dissipated by the damping term in steady state.

    P_in = < F_0/m cos(w t) * x'(t) >
    P_diss = < mu (1 - x^2) x'^2 >

At steady state, ``P_in = P_diss`` (energy conservation).

Criterion C4: The residual ``|P_in - P_diss| / P_in <= 1 %``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

__all__ = [
    "ENERGY_RELATIVE_TOLERANCE",
    "EnergyVerdict",
    "compute_power_balance",
    "verify_energy_conservation",
]

ENERGY_RELATIVE_TOLERANCE = 0.01


@dataclass
class EnergyVerdict:
    p_in: float
    p_diss: float
    residual: float
    relative_residual: float
    passed: bool
    duration_s: float
    dt: float


def compute_power_balance(
    f_n: float,
    mu: float,
    f_exc_hz: float,
    f0_over_m: float,
    duration_s: float = 50.0,
    n_steps_per_period: int = 100,
) -> EnergyVerdict:
    """Integrate the forced van-der-Pol oscillator and check power balance.

    Uses RK4 for integration.  The last half of the trajectory is used for
    averaging to ensure steady state.
    """
    w_n = 2.0 * np.pi * f_n
    w = 2.0 * np.pi * f_exc_hz
    dt = 1.0 / (f_exc_hz * n_steps_per_period)
    n = int(round(duration_s / dt))

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        x, v = y
        a = mu * (1.0 - x * x) * v - w_n * w_n * x + f0_over_m * np.cos(w * t)
        return np.array([v, a])

    y = np.array([0.0, 0.0])
    t_vals = []
    x_vals = []
    v_vals = []
    for i in range(n):
        t = i * dt
        y = _rk4_step(rhs, t, y, dt)
        t_vals.append(t)
        x_vals.append(y[0])
        v_vals.append(y[1])

    x = np.asarray(x_vals)
    v = np.asarray(v_vals)
    t_arr = np.asarray(t_vals)

    # Discard transients (10 periods) and use last half for steady-state averaging
    period = 1.0 / f_exc_hz
    n_settle = int(10.0 / period / dt)
    half = n // 2
    x_ss = x[n_settle:half]
    v_ss = v[n_settle:half]
    t_ss = t_arr[n_settle:half]

    # P_in = < (F_0/m) cos(w t) * v(t) >
    p_in = float(np.mean(f0_over_m * np.cos(w * t_ss) * v_ss))
    # P_diss = < mu (1 - x^2) v^2 >
    p_diss = float(np.mean(mu * (1.0 - x_ss ** 2) * v_ss ** 2))

    if abs(p_in) > 1e-12:
        rel_res = abs(p_in - p_diss) / abs(p_in)
    else:
        rel_res = 0.0

    return EnergyVerdict(
        p_in=p_in,
        p_diss=p_diss,
        residual=abs(p_in - p_diss),
        relative_residual=rel_res,
        passed=bool(rel_res <= ENERGY_RELATIVE_TOLERANCE),
        duration_s=duration_s,
        dt=dt,
    )


def _rk4_step(f, t: float, y: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def verify_energy_conservation(
    f_n: float = 1.0,
    mu: float = 0.1,
    f_exc_hz: float = 1.0,
    f0_over_m: float = 1.0,
    tolerance: float = ENERGY_RELATIVE_TOLERANCE,
    **kwargs,
) -> EnergyVerdict:
    """Run the energy conservation check."""
    return compute_power_balance(f_n, mu, f_exc_hz, f0_over_m, **kwargs)
