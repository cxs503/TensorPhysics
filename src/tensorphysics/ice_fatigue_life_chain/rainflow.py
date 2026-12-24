"""ASTM E1049-85 rainflow cycle counting.

Implements the standard two-point / three-point rainflow rules on a
sequence of turning points. Returns full and half cycles as
``(range, mean)`` pairs, following the ASTM E1049-85 convention
(half-cycles occur only at the start/end of the record).

Reference: ASTM E1049-85 "Standard Practice for Cycle Counting in
Fatigue Analysis". The algorithm is the canonical one reproduced in
Wirsching & Paepe (1987) and in the DNV-RP-C203 fatigue guidance.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class Cycle:
    """A counted cycle.

    Attributes
    ----------
    range : float
        Peak-to-valley stress range (absolute value).
    mean : float
        Mean of the peak and valley.
    is_full : bool
        True if a full cycle, False if a half cycle (from the
        start/end of the record).
    """

    range: float
    mean: float
    is_full: bool = True


def turning_points(x: np.ndarray) -> np.ndarray:
    """Reduce a signal to its sequence of turning points (peaks/valleys).

    Consecutive equal values are collapsed; the first and last samples
    are always retained so that boundary half-cycles are captured.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size < 3:
        return x.copy()

    # Collapse consecutive duplicates.
    keep = [0]
    for i in range(1, x.size):
        if x[i] != x[keep[-1]]:
            keep.append(i)
    x = x[keep]
    if x.size < 3:
        return x.copy()

    tp = [x[0]]
    for i in range(1, x.size - 1):
        a, b, c = x[i - 1], x[i], x[i + 1]
        if (b > a and b >= c) or (b < a and b <= c):
            if b != tp[-1]:
                tp.append(b)
    tp.append(x[-1])
    return np.asarray(tp, dtype=float)


def rainflow_count(x: np.ndarray) -> list[Cycle]:
    """Count cycles in ``x`` using ASTM E1049-85 rainflow rules.

    Parameters
    ----------
    x : array-like
        Stress (or stress-range) time history.

    Returns
    -------
    list[Cycle]
        Counted cycles. Full cycles have ``is_full=True``; boundary
        half-cycles have ``is_full=False``.
    """
    tp = turning_points(x)
    n = tp.size
    if n < 3:
        if n == 2:
            return [Cycle(abs(tp[1] - tp[0]), 0.5 * (tp[0] + tp[1]), False)]
        return []

    cycles: list[Cycle] = []
    pts = list(tp)
    i = 0
    while i + 2 < len(pts):
        x1, x2, x3 = pts[i], pts[i + 1], pts[i + 2]
        d1 = abs(x2 - x1)
        d2 = abs(x3 - x1)
        if d2 < d1:
            # |x3-x1| < |x2-x1|: delete x1; x2->x1, x3->x2.
            del pts[i]
        elif d2 == d1:
            # |x3-x1| = |x2-x1|: delete x1 and x2; x3->x1.
            del pts[i]
            del pts[i]
        else:
            # |x3-x1| > |x2-x1|: count half-cycle (x1, x2); delete x1.
            cycles.append(Cycle(d1, 0.5 * (x1 + x2)))
            del pts[i]
            i += 1

    # Remainder: 0, 1, or 2 points.
    rem = pts[i:] if i < len(pts) else []
    if len(rem) == 2:
        cycles.append(Cycle(abs(rem[1] - rem[0]), 0.5 * (rem[0] + rem[1]), False))
    # A single remaining point is uncounted (per ASTM E1049-85).
    return cycles


def rainflow_histogram(
    cycles: list[Cycle], n_bins: int = 20, max_range: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Build a range histogram of counted cycles.

    Returns ``(bin_edges, counts)`` where ``counts`` is the number of
    cycles (full cycles counted once, half cycles counted as 0.5) per
    bin.
    """
    if not cycles:
        return np.array([0.0, 1.0]), np.array([0.0])
    ranges = np.array([c.range for c in cycles])
    weights = np.array([1.0 if c.is_full else 0.5 for c in cycles])
    hi = max_range if max_range is not None else ranges.max()
    edges = np.linspace(0.0, hi, n_bins + 1)
    counts, _ = np.histogram(ranges, bins=edges, weights=weights)
    return edges, counts
