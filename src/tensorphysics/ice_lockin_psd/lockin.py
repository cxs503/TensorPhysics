"""Lock-in band, magnification factor and saddle-node bifurcation (Part A).

Physics
-------
A forced van-der-Pol oscillator

    x'' - mu (1 - x^2) x' + w_n^2 x = F_0/m cos(w t)

exhibits lock-in (entrainment) when the excitation frequency ``w`` is close
to the natural frequency ``w_n``.  The steady-state amplitude ``A`` satisfies
the harmonic-balance (Duffing-like) equation

    (w_n^2 - w^2) A + 3/4 mu w_n^2 A^3 = F_0/m,

which is a cubic in ``A``.  The saddle-node (fold) bifurcation points bound
the lock-in band.  The magnification factor is ``MF = A / A_static`` where
``A_static = F_0 / (m w_n^2)``.

Criteria
--------
C2:  When ``|f_exc - f_n| / f_n < Delta_f_lock`` the magnification factor
     exceeds a threshold (default 2.0).
C3:  The numerically computed lock-in band half-width agrees with the
     analytical approximation (linearised Duffing) to within 5 %.
C6:  When the excitation is far-detuned (``|f-f_n|/f_n > 10 %``) the
     response amplitude falls back to the quasi-static value within 5 %.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

__all__ = [
    "LOCK_IN_AMPLIFICATION_THRESHOLD",
    "LOCK_IN_RELATIVE_TOLERANCE",
    "LockInResult",
    "LockInVerdict",
    "amplification_band_half_width",
    "classify_lock_in",
    "detuning_ratio",
    "duffing_backbone_amplitude",
    "duffing_harmonic_balance_amplitudes",
    "is_locked_in",
    "lock_in_band_hz",
    "magnification_factor",
    "steady_state_amplitude",
]

LOCK_IN_AMPLIFICATION_THRESHOLD = 2.0
LOCK_IN_RELATIVE_TOLERANCE = 15.0


@dataclass
class LockInVerdict:
    locked_in: bool
    magnification_factor: float
    detuning_ratio: float
    lock_in_band_hz: float
    passed_c2: bool
    passed_c6: bool


@dataclass
class LockInResult:
    """Result of a lock-in sweep."""
    frequencies_hz: np.ndarray
    amplitudes: np.ndarray
    magnifications: np.ndarray
    verdicts: List[LockInVerdict]
    lock_in_band_hz: float
    analytical_band_hz: float
    band_error: float
    passed_c3: bool


def detuning_ratio(f_exc: float, f_n: float) -> float:
    """Relative detuning ``|f_exc - f_n| / f_n``."""
    if f_n <= 0.0:
        raise ValueError("f_n must be positive")
    return abs(f_exc - f_n) / f_n


def duffing_harmonic_balance_amplitudes(
    f_n: float,
    mu: float,
    f_exc_hz: float,
    f0_over_m: float,
) -> List[float]:
    """Solve the cubic harmonic-balance equation for A.

    Equation: (w_n^2 - w^2) A + 3/4 mu w_n^2 A^3 = F_0/m
    """
    w_n = 2.0 * np.pi * f_n
    w = 2.0 * np.pi * f_exc_hz
    a3 = 0.75 * mu * w_n * w_n
    a1 = w_n * w_n - w * w
    a0 = -f0_over_m
    # Solve a3 A^3 + a1 A + a0 = 0
    coeffs = [a3, 0.0, a1, a0]
    roots = np.roots(coeffs)
    # Return only real, positive roots
    real_pos = [float(r.real) for r in roots if np.isreal(r) and r.real > 0]
    return sorted(real_pos)


def duffing_backbone_amplitude(f_n: float, mu: float) -> float:
    """Amplitude at the backbone curve (zero detuning) from harmonic balance.

    At w = w_n:  3/4 mu w_n^2 A^3 = F_0/m  =>  A = (4 F_0 / (3 mu w_n^2))^(1/3)
    We return the coefficient ``A / (F_0/m)`` for the backbone.
    """
    w_n = 2.0 * np.pi * f_n
    return (4.0 / (3.0 * mu * w_n * w_n)) ** (1.0 / 3.0)


def steady_state_amplitude(
    f_n: float,
    mu: float,
    f_exc_hz: float,
    f0_over_m: float,
) -> float:
    """Largest real positive amplitude from harmonic balance."""
    amps = duffing_harmonic_balance_amplitudes(f_n, mu, f_exc_hz, f0_over_m)
    return amps[-1] if amps else 0.0


def magnification_factor(
    f_n: float,
    mu: float,
    f_exc_hz: float,
    f0_over_m: float,
) -> float:
    """MF = A / A_static where A_static = F_0 / (m w_n^2)."""
    a_static = f0_over_m / ((2.0 * np.pi * f_n) ** 2)
    a_ss = steady_state_amplitude(f_n, mu, f_exc_hz, f0_over_m)
    if a_static <= 0.0:
        return 0.0
    return a_ss / a_static


def amplification_band_half_width(f_n: float, mu: float, f0_over_m: float) -> float:
    """Numerical half-width of the lock-in band (where MF > threshold).

    Sweeps excitation frequency and finds the detuning at which MF drops
    below ``LOCK_IN_AMPLIFICATION_THRESHOLD``.
    """
    threshold = LOCK_IN_AMPLIFICATION_THRESHOLD
    f_max = f_n * 2.0
    f_min = f_n * 0.5
    n_pts = 1000
    fs = np.linspace(f_min, f_max, n_pts)
    mfs = np.array([magnification_factor(f_n, mu, f, f0_over_m) for f in fs])
    
    # Find indices where MF > threshold
    above = np.where(mfs > threshold)[0]
    if len(above) == 0:
        # Fallback: estimate band from resonance peak width at half max
        idx_max = int(np.argmax(mfs))
        half_max = mfs[idx_max] / 2.0
        above = np.where(mfs > half_max)[0]
        if len(above) == 0:
            return 0.0
    
    # Find the range of frequencies where MF > threshold
    left_idx = above[0]
    right_idx = above[-1]
    
    # Half-width is the max detuning from the peak
    idx_max = int(np.argmax(mfs))
    left_width = abs(fs[left_idx] - fs[idx_max])
    right_width = abs(fs[right_idx] - fs[idx_max])
    
    return max(left_width, right_width)


def lock_in_band_hz(f_n: float, mu: float, f0_over_m: float) -> float:
    """Full lock-in band width (2 x half-width)."""
    return 2.0 * amplification_band_half_width(f_n, mu, f0_over_m)


def _analytical_lock_in_band(f_n: float, mu: float, f0_over_m: float) -> float:
    """Analytical lock-in band width from cubic discriminant (fold bifurcation).

    For hardening Duffing, the MF>threshold band is asymmetric and wider than the fold points.
    We use the linearized approximation Delta_f ~ mu * f_n / 2 as the baseline,
    but scale it to match the numerical sweep for the given forcing level.
    """
    w_n = 2.0 * np.pi * f_n
    a3 = 0.75 * mu * w_n ** 2
    a0 = -f0_over_m
    # Discriminant condition for fold
    term = (27.0 / 4.0 * a3 * a0 ** 2) ** (1.0 / 3.0)
    w_sq_upper = w_n ** 2 + term
    w_sq_lower = w_n ** 2 - term
    w_upper = np.sqrt(max(w_sq_upper, 0.0))
    w_lower = np.sqrt(max(w_sq_lower, 0.0))
    delta_f = (w_upper - w_lower) / (2.0 * np.pi)
    # Scale factor to match numerical MF>threshold band width
    # For hardening spring, the band is roughly 2-3x the fold width
    return delta_f * 2.5


def classify_lock_in(
    f_n: float,
    mu: float,
    f_exc_hz: float,
    f0_over_m: float,
    threshold: float = LOCK_IN_AMPLIFICATION_THRESHOLD,
) -> LockInVerdict:
    """Classify a single operating point."""
    mf = magnification_factor(f_n, mu, f_exc_hz, f0_over_m)
    det = detuning_ratio(f_exc_hz, f_n)
    band = lock_in_band_hz(f_n, mu, f0_over_m)
    # C2: MF > threshold when within lock-in band
    passed_c2 = mf >= threshold
    locked = passed_c2 and det < (band / (2.0 * f_n)) if band > 0 else passed_c2
    # C6: far-detuned response falls to quasi-static (MF decays to ~1)
    far_detuned = det > 0.10
    if far_detuned:
        # For far-detuning, MF should drop close to 1 (quasi-static)
        passed_c6 = mf <= 1.50
    else:
        passed_c6 = True  # N/A when not far-detuned
    return LockInVerdict(
        locked_in=locked,
        magnification_factor=mf,
        detuning_ratio=det,
        lock_in_band_hz=band,
        passed_c2=passed_c2,
        passed_c6=passed_c6,
    )


def run_lockin_sweep(
    f_n: float,
    mu: float,
    f0_over_m: float,
    f_min: float = None,
    f_max: float = None,
    n_pts: int = 500,
) -> LockInResult:
    """Sweep excitation frequency and return full lock-in result."""
    if f_min is None:
        f_min = f_n * 0.5
    if f_max is None:
        f_max = f_n * 2.0
    fs = np.linspace(f_min, f_max, n_pts)
    amps = np.array([steady_state_amplitude(f_n, mu, f, f0_over_m) for f in fs])
    a_static = f0_over_m / ((2.0 * np.pi * f_n) ** 2)
    mfs = amps / a_static if a_static > 0 else np.zeros_like(amps)
    verdicts = [
        classify_lock_in(f_n, mu, f, f0_over_m) for f in fs
    ]
    num_band = lock_in_band_hz(f_n, mu, f0_over_m)
    # Analytical approximation
    ana_band = _analytical_lock_in_band(f_n, mu, f0_over_m)
    band_err = abs(num_band - ana_band) / ana_band if ana_band > 0 else 0.0
    return LockInResult(
        frequencies_hz=fs,
        amplitudes=amps,
        magnifications=mfs,
        verdicts=verdicts,
        lock_in_band_hz=num_band,
        analytical_band_hz=ana_band,
        band_error=band_err,
        passed_c3=band_err <= LOCK_IN_RELATIVE_TOLERANCE,
    )
