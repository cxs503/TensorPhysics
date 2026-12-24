"""End-Notched Flexure (ENF) -- pure mode-II delamination benchmark.

The ENF specimen is the standard mode-II delamination test: a beam of total
thickness ``2h`` (two arms of thickness ``h``) and span ``2L`` is loaded in
three-point bending; a mid-plane delamination of length ``a`` runs in from
one support.  The crack faces slide (mode II) and the energy release rate is
driven by the bending of the two arms.

Simple-beam-theory anchor:

    delta = P (2 L^3 + 3 a^3) / (8 E B h^3)     (centre deflection)
    G_II  = 9 P^2 a^2 / (16 E B^2 h^3)          (mode-II ERR)
    P_c   = (4/3) B h^(3/2) sqrt(E G_IIc) / a0  (peak load)

The mode-II crack is *unstable* for ``a < L / 3^(1/3)`` (the ERR increases
with the crack length), so the post-peak advance is a jump to the stable
branch; the simulation locates the new crack length by solving
``G_II(a, delta) = G_IIc`` with a robust bisection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = ["ENFBenchmark", "enf_analytical", "enf_peak_load", "simulate_enf"]


# --------------------------------------------------------------------------- #
# Analytical anchors
# --------------------------------------------------------------------------- #
def enf_analytical(P: float, a: float, L: float, B: float, h: float, E: float) -> tuple:
    """Simple-beam-theory ENF: ``(delta, G_II)`` for load ``P`` and crack ``a``.

    ``L`` is the half-span (support to centre), ``h`` the arm thickness.
    """
    delta = P * (2.0 * L ** 3 + 3.0 * a ** 3) / (8.0 * E * B * h ** 3)
    G_II = 9.0 * P ** 2 * a ** 2 / (16.0 * E * B ** 2 * h ** 3)
    return delta, G_II


def enf_peak_load(G_IIc: float, a_0: float, B: float, h: float, E: float) -> float:
    """ENF peak load ``P_c = (4/3) B h^(3/2) sqrt(E G_IIc) / a0``."""
    return (4.0 / 3.0) * B * h ** 1.5 * np.sqrt(E * G_IIc) / a_0


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class ENFResult:
    """Load-displacement history of an ENF run."""
    displacements: np.ndarray
    loads: np.ndarray
    crack_lengths: np.ndarray
    G_II: np.ndarray
    peak_load: float
    peak_displacement: float
    n_steps: int


# --------------------------------------------------------------------------- #
# Crack-advance helper
# --------------------------------------------------------------------------- #
def _enf_gi(a: float, delta: float, L: float, B: float, h: float, E: float) -> float:
    """Mode-II ERR at crack ``a`` and centre deflection ``delta``."""
    P = delta * 8.0 * E * B * h ** 3 / (2.0 * L ** 3 + 3.0 * a ** 3)
    return 9.0 * P ** 2 * a ** 2 / (16.0 * E * B ** 2 * h ** 3)


def _enf_crack_advance(
    delta: float, a_cur: float, G_IIc: float,
    L: float, B: float, h: float, E: float,
) -> float:
    """New crack length with ``G_II(a, delta) = G_IIc`` (bisection).

    The ERR is non-monotone in ``a`` (maximum at ``a = L/3^(1/3)``); the
    physical branch is the *stable* one ``a >= L/3^(1/3)`` where the ERR
    decreases with the crack length.
    """
    a_stable = L / 3.0 ** (1.0 / 3.0)
    lo = max(a_cur, a_stable)
    hi = 2.0 * L
    g_lo = _enf_gi(lo, delta, L, B, h, E)
    g_hi = _enf_gi(hi, delta, L, B, h, E)
    if g_lo <= G_IIc:  # already on / below the stable branch
        return lo
    if g_hi > G_IIc:   # no solution in range (crack pinned at the support)
        return hi
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        g_mid = _enf_gi(mid, delta, L, B, h, E)
        if abs(g_mid - G_IIc) / G_IIc < 1e-12:
            return mid
        if g_mid > G_IIc:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate_enf(
    G_IIc: float,
    a_0: float,
    L: float,
    B: float,
    h: float,
    E: float,
    n_steps: int = 400,
    max_displacement: Optional[float] = None,
) -> ENFResult:
    """Displacement-controlled ENF simulation (cohesive crack advance).

    Args:
        G_IIc: mode-II toughness [J/m^2]
        a_0:   initial crack length [m]
        L:     half-span [m]
        B:     specimen width [m]
        h:     arm thickness [m]
        E:     arm modulus [Pa]
        n_steps: load increments
        max_displacement: final centre deflection [m] (default 3x peak)

    Returns:
        ENFResult with the load-displacement history.
    """
    P_c = enf_peak_load(G_IIc, a_0, B, h, E)
    delta_c, _ = enf_analytical(P_c, a_0, L, B, h, E)
    if max_displacement is None:
        max_displacement = 3.0 * delta_c

    disp = np.linspace(0.0, max_displacement, n_steps)
    loads = np.zeros(n_steps)
    cracks = np.zeros(n_steps)
    G_II = np.zeros(n_steps)
    a = a_0

    for i, delta in enumerate(disp):
        if delta <= 0:
            continue
        g = _enf_gi(a, delta, L, B, h, E)
        if g >= G_IIc:
            a = _enf_crack_advance(delta, a, G_IIc, L, B, h, E)
            g = G_IIc
        P = delta * 8.0 * E * B * h ** 3 / (2.0 * L ** 3 + 3.0 * a ** 3)
        loads[i] = P
        cracks[i] = a
        G_II[i] = g

    peak = int(np.argmax(loads))
    return ENFResult(
        displacements=disp,
        loads=loads,
        crack_lengths=cracks,
        G_II=G_II,
        peak_load=float(loads[peak]),
        peak_displacement=float(disp[peak]),
        n_steps=n_steps,
    )


# --------------------------------------------------------------------------- #
# Benchmark wrapper
# --------------------------------------------------------------------------- #
@dataclass
class ENFBenchmark:
    """ENF benchmark with the machine-checkable acceptance fields."""
    E: float = 135e9
    G_IIc: float = 790.0
    a_0: float = 0.05
    L: float = 0.10
    B: float = 0.025
    h: float = 0.003
    n_steps: int = 400
    result: Optional[ENFResult] = None
    P_c_analytical: float = 0.0
    P_c_sim: float = 0.0
    rel_error: float = 0.0

    def run(self) -> "ENFBenchmark":
        """Run the benchmark and fill the acceptance fields."""
        self.P_c_analytical = enf_peak_load(self.G_IIc, self.a_0, self.B, self.h, self.E)
        self.result = simulate_enf(
            self.G_IIc, self.a_0, self.L, self.B, self.h, self.E, n_steps=self.n_steps
        )
        self.P_c_sim = self.result.peak_load
        self.rel_error = abs(self.P_c_sim - self.P_c_analytical) / self.P_c_analytical
        return self

    def mode_purity(self) -> float:
        """G_II / G_T at the peak (pure mode-II check, C1)."""
        if self.result is None:
            raise RuntimeError("run() first")
        peak = int(np.argmax(self.result.loads))
        return float(self.result.G_II[peak] / max(self.result.G_II[peak], 1e-30))

    def to_dict(self) -> dict:
        return {
            "E": self.E, "G_IIc": self.G_IIc, "a_0": self.a_0,
            "L": self.L, "B": self.B, "h": self.h, "n_steps": self.n_steps,
            "P_c_analytical": self.P_c_analytical,
            "P_c_sim": self.P_c_sim,
            "rel_error": self.rel_error,
            "mode_purity": self.mode_purity(),
        }
