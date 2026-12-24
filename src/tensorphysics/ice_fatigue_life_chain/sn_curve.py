"""S-N curves for fatigue life, DNV-RP-C203 D-grade weld.

The DNV-RP-C203 "Fatigue design of offshore steel structures" defines
S-N curves of the form::

    log10(N) = log10(C) - m * log10(S)

where ``S`` is the stress range (MPa), ``N`` the number of cycles to
failure, ``m`` the slope and ``C`` the intercept. For the D-grade
weld curve (air, no cathodic protection) the standard gives
``m = 3`` and ``log10(C) = 12.192``.

This module also provides a least-squares fit of an arbitrary set of
(S, N) data points and reports the coefficient of determination R^2,
used for acceptance criterion (c).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class DNV_SN_D:
    """DNV-RP-C203 D-grade weld S-N curve (air, no CP).

    m = 3, log10(C) = 12.192  =>  C = 10**12.192.
    """

    m: float = 3.0
    log_c: float = 12.192

    @property
    def c(self) -> float:
        return 10.0 ** self.log_c

    def n_at(self, s: np.ndarray | float) -> np.ndarray | float:
        """Cycles to failure at stress range ``s`` (MPa)."""
        s = np.asarray(s, dtype=float)
        return self.c * s ** (-self.m)

    def s_at(self, n: np.ndarray | float) -> np.ndarray | float:
        """Stress range for a target life ``n`` cycles."""
        n = np.asarray(n, dtype=float)
        return (self.c / n) ** (1.0 / self.m)


class SNCurve:
    """Generic S-N curve ``log10(N) = log10(C) - m*log10(S)``."""

    def __init__(self, m: float, log_c: float):
        self.m = float(m)
        self.log_c = float(log_c)

    @property
    def c(self) -> float:
        return 10.0 ** self.log_c

    def n_at(self, s: np.ndarray | float) -> np.ndarray | float:
        s = np.asarray(s, dtype=float)
        return self.c * s ** (-self.m)

    def s_at(self, n: np.ndarray | float) -> np.ndarray | float:
        n = np.asarray(n, dtype=float)
        return (self.c / n) ** (1.0 / self.m)


def sn_fit_r2(s: np.ndarray, n: np.ndarray) -> tuple[float, float, float]:
    """Least-squares fit of ``log10(N) = log10(C) - m*log10(S)``.

    Returns ``(m, log_c, r2)`` where ``r2`` is the coefficient of
    determination of the linear fit in log-log space.
    """
    s = np.asarray(s, dtype=float)
    n = np.asarray(n, dtype=float)
    log_s = np.log10(s)
    log_n = np.log10(n)
    # Fit log_n = a + b*log_s with b = -m, a = log_c.
    b, a = np.polyfit(log_s, log_n, 1)
    log_n_pred = a + b * log_s
    ss_res = float(np.sum((log_n - log_n_pred) ** 2))
    ss_tot = float(np.sum((log_n - np.mean(log_n)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    m = -b
    log_c = a
    return float(m), float(log_c), float(r2)
