"""Event localisation: zero-crossing detection via Brent root-finding.

For a time-varying constraint margin ``m(t)``, we locate the times where
``m(t) = 0`` (boundary crossings) using bracketing + Brent's method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

__all__ = [
    "EventLocator",
    "RootResult",
    "bracket_zero",
    "brent_root",
]


@dataclass(frozen=True)
class RootResult:
    """Result of a root-finding attempt.

    Attributes:
        t: Estimated root time (or bracket midpoint if failed).
        margin: Margin at ``t``.
        converged: Whether the root was found within tolerance.
        iterations: Number of function evaluations.
    """

    t: float
    margin: float
    converged: bool
    iterations: int = 0


def bracket_zero(
    f: Callable[[float], float],
    t_lo: float,
    t_hi: float,
    step: float = 0.01,
    max_steps: int = 10000,
) -> Optional[Tuple[float, float]]:
    """Bracket a zero-crossing of ``f`` in ``[t_lo, t_hi]``.

    Steps forward from ``t_lo`` with the given step size, looking for a sign
    change.  Returns ``(t_a, t_b)`` such that ``f(t_a) * f(t_b) <= 0``, or
    ``None`` if no bracket is found.
    """
    t = t_lo
    f_prev = f(t)
    n_steps = 0
    while t < t_hi:
        t_next = min(t + step, t_hi)
        n_steps += 1
        if n_steps > max_steps:
            break
        f_curr = f(t_next)
        if f_prev == 0.0:
            return (t, t_next)
        if f_prev * f_curr <= 0.0:
            return (t, t_next)
        t = t_next
        f_prev = f_curr
    return None


def brent_root(
    f: Callable[[float], float],
    t_lo: float,
    t_hi: float,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> RootResult:
    """Brent's method for root-finding in ``[t_lo, t_hi]``.

    Returns a :class:`RootResult` with the estimated root.
    """
    fa = f(t_lo)
    fb = f(t_hi)
    if fa * fb > 0.0:
        # No sign change; return midpoint
        t_mid = (t_lo + t_hi) / 2.0
        return RootResult(t=t_mid, margin=f(t_mid), converged=False, iterations=0)

    a, b = t_lo, t_hi
    fa, fb = f(a), f(b)

    for i in range(1, max_iter + 1):
        # Bisection
        s = (a + b) / 2.0
        fs = f(s)
        if fs == 0.0 or (b - a) / 2.0 < tol:
            return RootResult(t=s, margin=fs, converged=True, iterations=i)
        if fa * fs < 0:
            b = s
            fb = fs
        else:
            a = s
            fa = fs

    return RootResult(t=(a + b) / 2.0, margin=f((a + b) / 2.0), converged=False, iterations=max_iter)


class EventLocator:
    """Locates zero-crossing events for a time-varying margin function.

    Attributes:
        step: Step size for bracketing.
        tol: Tolerance for Brent's method.
        max_iter: Maximum iterations for Brent's method.
    """

    def __init__(
        self,
        step: float = 0.01,
        tol: float = 1e-9,
        max_iter: int = 100,
    ):
        self.step = step
        self.tol = tol
        self.max_iter = max_iter

    def find_events(
        self,
        margin_fn: Callable[[float], float],
        t_start: float,
        t_end: float,
    ) -> Tuple[float, ...]:
        """Find all zero-crossing times in ``[t_start, t_end]``.

        Returns a sorted tuple of event times.
        """
        events = []
        t = t_start
        f_prev = margin_fn(t)
        while t < t_end:
            t_next = min(t + self.step, t_end)
            f_curr = margin_fn(t_next)
            if f_prev * f_curr <= 0.0:
                # Bracket found; refine with Brent
                root = brent_root(
                    margin_fn, t, t_next, tol=self.tol, max_iter=self.max_iter
                )
                if root.converged:
                    events.append(root.t)
            t = t_next
            f_prev = f_curr
        return tuple(sorted(events))
