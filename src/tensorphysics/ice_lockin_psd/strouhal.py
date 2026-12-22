"""Strouhal-number identity verification (Part A, criterion C1).

Physics
-------
For vortex shedding off a bluff body of characteristic scale ``D`` in a
stream of speed ``V`` the shedding frequency ``f`` is related to the flow by
the Strouhal number

    St = f D / V.

For a circular cylinder at ``Re > 1000`` the classical experimental anchor is
``St ~= 0.2`` (Roshko 1954; Sarpkaya 1979).

To make the identity *computed* rather than asserted, we integrate a
van-der-Pol wake oscillator (the standard reduced-order model of the
von Karman street, e.g. the wake equation of Sarpkaya 1979)

    x'' - mu (1 - x^2) x' + w_w^2 x = 0,      w_w = 2 pi St V / D,

extract the dominant frequency of the limit cycle with an FFT, and form the
"measured" Strouhal number ``St_meas = f_fft D / V``.  The criterion is

    |St_meas - St_target| / St_target <= 2 %.

The van-der-Pol nonlinearity shifts the limit-cycle frequency slightly away
from ``w_w``; for the small wake nonlinearity used here the shift is well
inside the 2 % band, which is exactly what the check measures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

__all__ = [
    "STROUHAL_CYLINDER_RE1000",
    "StrouhalResult",
    "strouhal_number",
    "wake_oscillator_frequency",
    "verify_strouhal_identity",
]

#: Classical cylinder anchor for Re > 1000.
STROUHAL_CYLINDER_RE1000 = 0.2


@dataclass
class StrouhalResult:
    """Outcome of the Strouhal identity check."""

    st_target: float
    st_measured: float
    relative_error: float
    frequency_target_hz: float
    frequency_measured_hz: float
    reynolds: float
    passed: bool
    tolerance: float
    time_history: np.ndarray
    dt: float
    spectrum: np.ndarray
    spectrum_frequencies: np.ndarray


def strouhal_number(frequency_hz: float, diameter_m: float, velocity_m_s: float) -> float:
    """``St = f D / V``."""
    if frequency_hz <= 0.0 or diameter_m <= 0.0 or velocity_m_s <= 0.0:
        raise ValueError("frequency, diameter and velocity must all be positive")
    return frequency_hz * diameter_m / velocity_m_s


def _rk4_step(f, t: float, y: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def wake_oscillator_frequency(
    strouhal: float,
    diameter_m: float,
    velocity_m_s: float,
    mu: float = 0.1,
    duration_s: float = 40.0,
    n_steps_per_period: int = 200,
    settle_periods: int = 5,
) -> Dict[str, object]:
    """Integrate the van-der-Pol wake oscillator and FFT-extract its frequency.

    Parameters
    ----------
    strouhal:
        Target Strouhal number; the oscillator natural frequency is
        ``w_w = 2 pi St V / D``.
    diameter_m, velocity_m_s:
        Cylinder scale and stream speed.
    mu:
        Wake nonlinearity (small: keeps the limit-cycle frequency close to
        the linear value).
    duration_s, n_steps_per_period, settle_periods:
        Integration length / resolution / transients discarded before the FFT.

    Returns
    -------
    dict with ``frequency_hz``, ``time_history``, ``dt``, ``spectrum``,
    ``spectrum_frequencies``.
    """
    if strouhal <= 0.0:
        raise ValueError("strouhal must be positive")
    f_target = strouhal * velocity_m_s / diameter_m
    w_w = 2.0 * np.pi * f_target
    dt = 1.0 / (f_target * n_steps_per_period)
    n = int(round(duration_s / dt))

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        x, v = y
        a = -mu * (1.0 - x * x) * v + (-w_w * w_w) * x
        return np.array([v, a])

    y = np.array([0.05, 0.0])  # small seed -> limit cycle
    t0 = settle_periods / f_target
    n_settle = int(round(t0 / dt))
    history: list[float] = []
    for i in range(n):
        y = _rk4_step(rhs, i * dt, y, dt)
        if i >= n_settle:
            history.append(float(y[0]))

    x = np.asarray(history)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), d=dt)
    # Exclude DC and pick the dominant line.
    spec[0] = 0.0
    f_meas = float(freqs[int(np.argmax(spec))])
    return {
        "frequency_hz": f_meas,
        "time_history": x,
        "dt": dt,
        "spectrum": spec,
        "spectrum_frequencies": freqs,
    }


def verify_strouhal_identity(
    strouhal_target: float = STROUHAL_CYLINDER_RE1000,
    diameter_m: float = 0.5,
    velocity_m_s: float = 2.0,
    kinematic_viscosity_m2_s: float = 1.6e-6,
    tolerance: float = 0.02,
    **osc_kwargs,
) -> StrouhalResult:
    """Run the identity check and return a machine-adjudicable result.

    C1: ``|St_meas - St_target| / St_target <= tolerance`` (2 %).
    """
    osc = wake_oscillator_frequency(
        strouhal_target, diameter_m, velocity_m_s, **osc_kwargs
    )
    f_meas = float(osc["frequency_hz"])
    st_meas = strouhal_number(f_meas, diameter_m, velocity_m_s)
    rel_err = abs(st_meas - strouhal_target) / strouhal_target
    reynolds = velocity_m_s * diameter_m / kinematic_viscosity_m2_s
    return StrouhalResult(
        st_target=strouhal_target,
        st_measured=st_meas,
        relative_error=rel_err,
        frequency_target_hz=strouhal_target * velocity_m_s / diameter_m,
        frequency_measured_hz=f_meas,
        reynolds=reynolds,
        passed=bool(rel_err <= tolerance),
        tolerance=tolerance,
        time_history=np.asarray(osc["time_history"]),
        dt=float(osc["dt"]),
        spectrum=np.asarray(osc["spectrum"]),
        spectrum_frequencies=np.asarray(osc["spectrum_frequencies"]),
    )
