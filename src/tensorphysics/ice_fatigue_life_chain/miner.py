"""Miner's rule linear damage accumulation and fatigue life.

Miner's rule::

    D = sum_i (n_i / N_i)

where ``n_i`` is the number of applied cycles in bin ``i`` and
``N_i`` the cycles to failure at that stress range. Failure is
predicted when ``D >= 1``. The fatigue life of a simulation window of
duration ``T_sim`` is ``T_fatigue = T_sim / D``.
"""

from __future__ import annotations

import numpy as np

from .rainflow import Cycle
from .sn_curve import SNCurve


def miner_damage(cycles: list[Cycle], sn: SNCurve) -> float:
    """Compute Miner's damage ``D`` for a set of counted cycles.

    Half-cycles contribute 0.5 to the cycle count (per ASTM E1049-85
    convention for boundary cycles). Cycles with a stress range below
    the fatigue limit (where ``N_i`` would exceed a very large number)
    still contribute, but ranges <= 0 are ignored.
    """
    d = 0.0
    for c in cycles:
        if c.range <= 0.0:
            continue
        n_i = 1.0 if c.is_full else 0.5
        n_fail = sn.n_at(c.range)
        if not np.isfinite(n_fail) or n_fail <= 0:
            continue
        d += n_i / n_fail
    return float(d)


def fatigue_life(cycles: list[Cycle], sn: SNCurve, t_sim: float) -> float:
    """Fatigue life ``T_fatigue = T_sim / D`` (seconds).

    Returns ``inf`` if no damage accumulated (``D == 0``).
    """
    d = miner_damage(cycles, sn)
    if d <= 0.0:
        return float("inf")
    return float(t_sim) / d
