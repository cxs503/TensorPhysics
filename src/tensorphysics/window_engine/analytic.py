"""Analytical anchors: closed-form solutions for linear time-varying constraints.

For a single constraint of the form::

    g(θ, t) = a·θ + b·sin(ωt) − c

the window-open duration (time within ``[0, T]`` where ``g(θ, t) ≥ 0``)
has a closed-form solution when ``|b| < |c - a·θ|`` (always feasible) or
``|b| > |c - a·θ|`` (partially feasible).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

__all__ = [
    "linear_window_duration",
]


def linear_window_duration(
    a: float,
    b: float,
    omega: float,
    c: float,
    theta: float,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    tol: float = 1e-12,
) -> float:
    """Compute the window-open duration for ``a·θ + b·sin(ωt) − c ≥ 0``.

    The constraint is feasible when::

        sin(ωt) ≥ (c - a·θ) / b   (if b > 0)
        sin(ωt) ≤ (c - a·θ) / b   (if b < 0)

    Let ``k = (c - a·θ) / b``.  If ``|k| ≤ 1``, the feasible intervals within
    one period ``[0, 2π/|ω|]`` are::

        For b > 0: sin(ωt) ≥ k
            - If k ≥ 0: t ∈ [arcsin(k)/ω, (π - arcsin(k))/ω], duration = (π - 2·arcsin(k))/ω
            - If k < 0: t ∈ [0, (π - arcsin(k))/ω] ∪ [(2π + arcsin(k))/ω, 2π/ω], duration = (π - 2·arcsin(k))/ω
        For b < 0: sin(ωt) ≤ k
            - If k ≤ 0: t ∈ [(π - arcsin(-k))/ω, (2π + arcsin(-k))/ω], duration = (π - 2·arcsin(-k))/ω
            - If k > 0: t ∈ [0, arcsin(k)/ω] ∪ [(2π - arcsin(k))/ω, 2π/ω], duration = (π - 2·arcsin(k))/ω

    The duration per period is always ``(π - 2·arcsin(k))/ω`` for b > 0, or
    ``(π - 2·arcsin(-k))/ω`` for b < 0.  This can be unified as
    ``(π - 2·arcsin(k·sign(b)))/ω``.

    If ``|k| > 1``, the constraint is either always feasible (duration = period)
    or never feasible (duration = 0).

    Parameters:
        a, b, omega, c, theta: Coefficients of the linear time-varying constraint.
        t_start, t_end: Time window boundaries.
        tol: Numerical tolerance.

    Returns:
        Window-open duration in ``[t_start, t_end]``.
    """
    if t_end is None:
        if omega != 0:
            t_end = 2 * math.pi / abs(omega)
        else:
            t_end = 1.0

    if omega == 0:
        # Static case
        val = a * theta + b * 0.0 - c
        return t_end - t_start if val >= 0 else 0.0

    k = (c - a * theta) / b
    period = 2 * math.pi / abs(omega)

    if abs(k) <= 1.0 - tol:
        # Partially feasible
        # Duration per period: (π - 2·arcsin(k·sign(b)))/ω
        if b > 0:
            duration_per_period = (math.pi - 2 * math.asin(k)) / omega
        else:
            duration_per_period = (math.pi - 2 * math.asin(-k)) / omega
        
        # Number of full periods in [t_start, t_end]
        total_duration = t_end - t_start
        n_full = int(total_duration / period)
        remaining = total_duration - n_full * period
        
        total = n_full * duration_per_period
        
        # Handle remaining interval exactly
        # The feasible intervals in one period [0, period] depend on the sign of b and k
        
        rem_start = t_start + n_full * period
        rem_end = t_end
        
        if b > 0:
            # sin(ωt) ≥ k
            if k >= 0:
                # t ∈ [arcsin(k)/ω, (π - arcsin(k))/ω]
                t1 = math.asin(k) / omega
                t2 = (math.pi - math.asin(k)) / omega
                
                # Intersect with [rem_start, rem_end]
                overlap_lo = max(t1, rem_start)
                overlap_hi = min(t2, rem_end)
                
                if overlap_lo < overlap_hi:
                    total += overlap_hi - overlap_lo
            else:
                # k < 0: t ∈ [0, (π - arcsin(k))/ω] ∪ [(2π + arcsin(k))/ω, 2π/ω]
                t1_lo = 0.0
                t1_hi = (math.pi - math.asin(k)) / omega
                t2_lo = (2 * math.pi + math.asin(k)) / omega
                t2_hi = period
                
                # First interval
                overlap_lo = max(t1_lo, rem_start)
                overlap_hi = min(t1_hi, rem_end)
                if overlap_lo < overlap_hi:
                    total += overlap_hi - overlap_lo
                
                # Second interval
                overlap_lo = max(t2_lo, rem_start)
                overlap_hi = min(t2_hi, rem_end)
                if overlap_lo < overlap_hi:
                    total += overlap_hi - overlap_lo
        else:
            # b < 0: sin(ωt) ≤ k
            if k <= 0:
                # t ∈ [(π - arcsin(-k))/ω, (2π + arcsin(-k))/ω]
                t1 = (math.pi - math.asin(-k)) / omega
                t2 = (2 * math.pi + math.asin(-k)) / omega
                
                # Intersect with [rem_start, rem_end]
                overlap_lo = max(t1, rem_start)
                overlap_hi = min(t2, rem_end)
                
                if overlap_lo < overlap_hi:
                    total += overlap_hi - overlap_lo
            else:
                # k > 0: t ∈ [0, arcsin(k)/ω] ∪ [(2π - arcsin(k))/ω, 2π/ω]
                t1_lo = 0.0
                t1_hi = math.asin(k) / omega
                t2_lo = (2 * math.pi - math.asin(k)) / omega
                t2_hi = period
                
                # First interval
                overlap_lo = max(t1_lo, rem_start)
                overlap_hi = min(t1_hi, rem_end)
                if overlap_lo < overlap_hi:
                    total += overlap_hi - overlap_lo
                
                # Second interval
                overlap_lo = max(t2_lo, rem_start)
                overlap_hi = min(t2_hi, rem_end)
                if overlap_lo < overlap_hi:
                    total += overlap_hi - overlap_lo
                    
        return total
    elif k > 1.0:
        # Never feasible (sin(ωt) can't be >= k > 1)
        return 0.0
    elif k < -1.0:
        # Always feasible (sin(ωt) is always <= k < -1 is false, but if b < 0,
        # the inequality flips. Let's handle this carefully.)
        # Actually, if k < -1, then (c - a*theta)/b < -1.
        # If b > 0: sin(ωt) >= k (always true since sin >= -1 > k)
        # If b < 0: sin(ωt) <= k (always false since sin >= -1 > k is false... wait)
        # Let's re-derive:
        # a*theta + b*sin(ωt) - c >= 0
        # b*sin(ωt) >= c - a*theta
        # If b > 0: sin(ωt) >= (c - a*theta)/b = k. If k < -1, always true.
        # If b < 0: sin(ωt) <= (c - a*theta)/b = k. If k > 1, always true.
        # So if k < -1 and b > 0: always feasible.
        # If k > 1 and b < 0: always feasible.
        if (b > 0 and k < -1.0) or (b < 0 and k > 1.0):
            return t_end - t_start
        else:
            return 0.0
    else:
        # |k| == 1 (boundary case)
        return 0.0  # Measure zero
