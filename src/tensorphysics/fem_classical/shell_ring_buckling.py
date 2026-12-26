"""Thin cylindrical shell under uniform external pressure: ring buckling solver.

Implements the classical Donnell/ring buckling analysis for a long thin
cylindrical shell under uniform external pressure.  The shell is modelled as
a ring (no axial variation, plane strain) with circumferential wave number n.

The critical pressure for mode n is

    p_n = (n^2 - 1) E t^3 / (12 (1 - nu^2) R^3)

for n >= 2.  The minimum over n gives the classical Timoshenko & Gere result
for the long-tube n=2 ovalization mode.

This module provides:
1. ``ring_buckling_pressure(n, E, nu, t, R)`` — analytical critical pressure
   for a given circumferential wave number n.
2. ``ring_buckling_minimum(E, nu, t, R, n_min=2, n_max=20)`` — minimum
   critical pressure over a range of n.
3. ``ring_buckling_mode_curve(E, nu, t, R, n_range)`` — full mode curve
   (p_n vs n) for sensitivity analysis.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

__all__ = [
    "ring_buckling_pressure",
    "ring_buckling_minimum",
    "ring_buckling_mode_curve",
    "CylindricalShellExternalPressure",
]


def ring_buckling_pressure(n: int, E: float, nu: float, t: float, R: float) -> float:
    """Analytical critical pressure for circumferential mode n.

    Parameters
    ----------
    n : int
        Circumferential wave number (n >= 2).
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio.
    t : float
        Wall thickness [m].
    R : float
        Mid-surface radius [m].

    Returns
    -------
    p_cr : float
        Critical uniform external pressure [Pa].

    Notes
    -----
    Formula from Timoshenko & Gere (1961), Sec. 11.4:

        p_n = (n^2 - 1) E t^3 / (12 (1 - nu^2) R^3)

    This is the plane-strain ring buckling result (Love's equation for a ring
    with plane-strain modulus E' = E / (1 - nu^2)).
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    D_eff = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    return float((n ** 2 - 1) * D_eff / (R ** 3))


def ring_buckling_minimum(E: float, nu: float, t: float, R: float,
                          n_min: int = 2, n_max: int = 20) -> Dict[str, float]:
    """Minimum critical pressure over a range of circumferential wave numbers.

    Parameters
    ----------
    E, nu, t, R : float
        Material and geometric parameters.
    n_min, n_max : int
        Range of wave numbers to scan.

    Returns
    -------
    dict
        p_cr [Pa], n_crit, p_curve (dict of n -> p_n).
    """
    best_p = float("inf")
    best_n = -1
    p_curve = {}
    for n in range(n_min, n_max + 1):
        p_n = ring_buckling_pressure(n, E, nu, t, R)
        p_curve[n] = p_n
        if p_n < best_p:
            best_p = p_n
            best_n = n
    return {
        "p_cr": float(best_p),
        "n_crit": int(best_n),
        "p_curve": p_curve,
    }


def ring_buckling_mode_curve(E: float, nu: float, t: float, R: float,
                             n_range: List[int]) -> Dict[int, float]:
    """Full mode curve (p_n vs n).

    Parameters
    ----------
    n_range : list of int
        Circumferential wave numbers to evaluate.

    Returns
    -------
    dict
        n -> p_n mapping.
    """
    return {n: ring_buckling_pressure(n, E, nu, t, R) for n in n_range}


@dataclass(frozen=True)
class CylindricalShellExternalPressure:
    """Thin cylindrical shell under uniform external pressure (ring model).

    Parameters
    ----------
    R : float
        Mid-surface radius [m].
    t : float
        Wall thickness [m].
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio.
    n_modes : list of int
        Circumferential wave numbers to scan.
    """

    R: float
    t: float
    E: float
    nu: float
    n_modes: List[int] = None

    def __post_init__(self):
        if self.n_modes is None:
            object.__setattr__(self, "n_modes", list(range(2, 9)))

    @property
    def D_eff(self) -> float:
        """Effective flexural rigidity (plane strain) [N m]."""
        return self.E * self.t ** 3 / (12.0 * (1.0 - self.nu ** 2))

    def buckling_pressure(self, n: int) -> float:
        """Critical pressure for mode n [Pa]."""
        return ring_buckling_pressure(n, self.E, self.nu, self.t, self.R)

    def buckling_minimum(self) -> Dict[str, float]:
        """Minimum critical pressure over all scanned modes.

        Returns
        -------
        dict
            p_cr [Pa], n_crit, p_curve (dict of n -> p_n).
        """
        return ring_buckling_minimum(self.E, self.nu, self.t, self.R,
                                     n_min=min(self.n_modes),
                                     n_max=max(self.n_modes))

    def mode_curve(self) -> Dict[int, float]:
        """Full mode curve (p_n vs n)."""
        return ring_buckling_mode_curve(self.E, self.nu, self.t, self.R,
                                        self.n_modes)
