"""Mixed-Mode Bending (MMB) -- B-K mixed-mode delamination benchmark.

The MMB specimen combines mode-I (DCB) and mode-II (ENF) loading through a
lever arm of length ``c``: the total load ``P`` at the lever end splits into

    P_I  = (3c - L) / (4L) * P      (mode-I component at the crack tip)
    P_II = (c + L) / (4L) * P       (mode-II component)

so the mode mixity ``psi = G_II / (G_I + G_II)`` is set by the lever arm and
is *independent of the crack length* (both ERRs scale with ``a^2``).  The
B-K criterion ``G_c = G_Ic + (G_IIc - G_Ic) psi^eta`` then fixes the peak
load.

Simple-beam-theory anchors:

    G_I  = 12 P_I^2 a^2 / (E B^2 h^3)
    G_II =  9 P_II^2 a^2 / (16 E B^2 h^3)
    delta = (3c-L)^2/(4L^2) * 8 P a^3/(E B h^3)
          + (c+L)^2/(4L^2) * P (2L^3 + 3a^3)/(8 E B h^3)

The total ERR ``G_T(a)`` is non-monotone in the crack length (it grows for
small ``a`` and decays once the DCB compliance ``~ a^3`` dominates), so the
post-peak advance is a jump to the stable branch; the simulation locates the
new crack length by solving ``G_T(a, delta) = G_c(psi)`` with a robust
bisection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .interface3d import Cohesive3DProperties

__all__ = ["MMBBenchmark", "mmb_mode_mixity", "mmb_peak_load", "simulate_mmb"]


# --------------------------------------------------------------------------- #
# Analytical anchors
# --------------------------------------------------------------------------- #
def mmb_mode_mixity(c: float, L: float) -> float:
    """Mode mixity ``psi = G_II / (G_I + G_II)`` for lever arm ``c``.

    Independent of the crack length (both ERRs scale with ``a^2``).
    """
    p_I = (3.0 * c - L) / (4.0 * L)
    p_II = (c + L) / (4.0 * L)
    G_I = 12.0 * p_I ** 2
    G_II = 9.0 * p_II ** 2 / 16.0
    G_T = G_I + G_II
    if G_T <= 1e-30:
        return 0.0
    return float(np.clip(G_II / G_T, 0.0, 1.0))


def _mmb_energy_release_rate(P: float, a: float, c: float, L: float,
                             B: float, h: float, E: float) -> tuple:
    """``(G_I, G_II, G_T)`` for the MMB at load ``P`` and crack ``a``."""
    p_I = (3.0 * c - L) / (4.0 * L) * P
    p_II = (c + L) / (4.0 * L) * P
    G_I = 12.0 * p_I ** 2 * a ** 2 / (E * B ** 2 * h ** 3)
    G_II = 9.0 * p_II ** 2 * a ** 2 / (16.0 * E * B ** 2 * h ** 3)
    return G_I, G_II, G_I + G_II


def _mmb_compliance(a: float, c: float, L: float, B: float, h: float,
                    E: float) -> float:
    """Load-point compliance ``C = delta / P`` [m/N]."""
    C_dcb = 8.0 * a ** 3 / (E * B * h ** 3)
    C_enf = (2.0 * L ** 3 + 3.0 * a ** 3) / (8.0 * E * B * h ** 3)
    return (3.0 * c - L) ** 2 / (4.0 * L ** 2) * C_dcb + (c + L) ** 2 / (4.0 * L ** 2) * C_enf


def _mmb_gT(a: float, delta: float, c: float, L: float,
            B: float, h: float, E: float) -> float:
    """Total ERR at crack ``a`` and load-point displacement ``delta``."""
    P = delta / _mmb_compliance(a, c, L, B, h, E)
    _, _, gT = _mmb_energy_release_rate(P, a, c, L, B, h, E)
    return gT


def _mmb_stable_crack_length(c: float, L: float, B: float, h: float,
                             E: float) -> float:
    """Crack length where ``dG_T/da`` changes sign (ERR maximum).

    ``G_T(a) = d^2 K a^2 / (E B^2 h^3 (A a^3 + B0)^2)`` with
    ``A = (3c-L)^2/(4L^2) * 8/(E B h^3)`` and
    ``B0 = (c+L)^2/(4L^2) * 2L^3/(8 E B h^3)``; the maximum is at
    ``a* = (B0 / (2 A))^(1/3)``.
    """
    # C(a) = A_total * a^3 + B0  with the DCB (8a^3) and ENF (3a^3) terms
    A_dcb = (3.0 * c - L) ** 2 / (4.0 * L ** 2) * 8.0 / (E * B * h ** 3)
    A_enf = (c + L) ** 2 / (4.0 * L ** 2) * 3.0 / (8.0 * E * B * h ** 3)
    A = A_dcb + A_enf
    B0 = (c + L) ** 2 / (4.0 * L ** 2) * (2.0 * L ** 3) / (8.0 * E * B * h ** 3)
    if A <= 0 or B0 <= 0:
        return L
    return float((B0 / (2.0 * A)) ** (1.0 / 3.0))


def _mmb_crack_advance(
    delta: float, a_cur: float, G_c: float,
    c: float, L: float, B: float, h: float, E: float,
) -> float:
    """New crack length with ``G_T(a, delta) = G_c`` (bisection, stable branch)."""
    a_stable = _mmb_stable_crack_length(c, L, B, h, E)
    lo = max(a_cur, a_stable)
    hi = 2.0 * L
    g_lo = _mmb_gT(lo, delta, c, L, B, h, E)
    g_hi = _mmb_gT(hi, delta, c, L, B, h, E)
    if g_lo <= G_c:  # already on / below the stable branch
        return lo
    if g_hi > G_c:   # no solution in range (crack pinned at the support)
        return hi
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        g_mid = _mmb_gT(mid, delta, c, L, B, h, E)
        if abs(g_mid - G_c) / G_c < 1e-12:
            return mid
        if g_mid > G_c:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mmb_peak_load(
    G_Ic: float,
    G_IIc: float,
    eta: float,
    c: float,
    L: float,
    a_0: float,
    B: float,
    h: float,
    E: float,
) -> float:
    """MMB peak load from the B-K criterion ``G_T = G_c(psi)``."""
    psi = mmb_mode_mixity(c, L)
    G_c = G_Ic + (G_IIc - G_Ic) * (psi ** eta)
    p_I = (3.0 * c - L) / (4.0 * L)
    p_II = (c + L) / (4.0 * L)
    # G_T = P^2 a^2 [ 12 p_I^2 / (E B^2 h^3) + 9 p_II^2 / (16 E B^2 h^3) ]
    K = 12.0 * p_I ** 2 + 9.0 * p_II ** 2 / 16.0
    return float(np.sqrt(G_c * E * B ** 2 * h ** 3 / (a_0 ** 2 * K)))


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class MMBResult:
    """Load-displacement history of an MMB run."""
    displacements: np.ndarray
    loads: np.ndarray
    crack_lengths: np.ndarray
    G_I: np.ndarray
    G_II: np.ndarray
    G_T: np.ndarray
    psi: float
    G_c: float
    peak_load: float
    peak_displacement: float
    n_steps: int


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate_mmb(
    G_Ic: float,
    G_IIc: float,
    eta: float,
    c: float,
    L: float,
    a_0: float,
    B: float,
    h: float,
    E: float,
    n_steps: int = 400,
    max_displacement: Optional[float] = None,
) -> MMBResult:
    """Displacement-controlled MMB simulation (B-K crack advance).

    Args:
        G_Ic / G_IIc / eta: B-K material parameters
        c:   lever-arm length [m]
        L:   half-span [m]
        a_0: initial crack length [m]
        B:   specimen width [m]
        h:   arm thickness [m]
        E:   arm modulus [Pa]
        n_steps: load increments
        max_displacement: final load-point displacement [m]

    Returns:
        MMBResult with the load / displacement / ERR history.
    """
    psi = mmb_mode_mixity(c, L)
    G_c = G_Ic + (G_IIc - G_Ic) * (psi ** eta)
    P_c = mmb_peak_load(G_Ic, G_IIc, eta, c, L, a_0, B, h, E)
    delta_c = P_c * _mmb_compliance(a_0, c, L, B, h, E)
    if max_displacement is None:
        max_displacement = 3.0 * delta_c

    disp = np.linspace(0.0, max_displacement, n_steps)
    loads = np.zeros(n_steps)
    cracks = np.zeros(n_steps)
    G_I = np.zeros(n_steps)
    G_II = np.zeros(n_steps)
    G_T = np.zeros(n_steps)
    a = a_0

    for i, delta in enumerate(disp):
        if delta <= 0:
            continue
        P = delta / _mmb_compliance(a, c, L, B, h, E)
        gI, gII, gT = _mmb_energy_release_rate(P, a, c, L, B, h, E)
        if gT >= G_c:
            a = _mmb_crack_advance(delta, a, G_c, c, L, B, h, E)
            P = delta / _mmb_compliance(a, c, L, B, h, E)
            gI, gII, gT = _mmb_energy_release_rate(P, a, c, L, B, h, E)
            gT = G_c
        loads[i] = P
        cracks[i] = a
        G_I[i] = gI
        G_II[i] = gII
        G_T[i] = gT

    peak = int(np.argmax(loads))
    return MMBResult(
        displacements=disp,
        loads=loads,
        crack_lengths=cracks,
        G_I=G_I,
        G_II=G_II,
        G_T=G_T,
        psi=psi,
        G_c=G_c,
        peak_load=float(loads[peak]),
        peak_displacement=float(disp[peak]),
        n_steps=n_steps,
    )


# --------------------------------------------------------------------------- #
# Benchmark wrapper
# --------------------------------------------------------------------------- #
@dataclass
class MMBBenchmark:
    """MMB benchmark with the machine-checkable acceptance fields."""
    E: float = 135e9
    G_Ic: float = 280.0
    G_IIc: float = 790.0
    eta: float = 1.75
    c: float = 0.06
    L: float = 0.10
    a_0: float = 0.05
    B: float = 0.025
    h: float = 0.003
    n_steps: int = 400
    result: Optional[MMBResult] = None
    P_c_analytical: float = 0.0
    P_c_sim: float = 0.0
    rel_error: float = 0.0

    def run(self) -> "MMBBenchmark":
        """Run the benchmark and fill the acceptance fields."""
        self.P_c_analytical = mmb_peak_load(
            self.G_Ic, self.G_IIc, self.eta, self.c, self.L,
            self.a_0, self.B, self.h, self.E,
        )
        self.result = simulate_mmb(
            self.G_Ic, self.G_IIc, self.eta, self.c, self.L,
            self.a_0, self.B, self.h, self.E, n_steps=self.n_steps,
        )
        self.P_c_sim = self.result.peak_load
        self.rel_error = abs(self.P_c_sim - self.P_c_analytical) / self.P_c_analytical
        return self

    def mode_mixity(self) -> float:
        """Target mode mixity ``psi`` (set by the lever arm)."""
        return mmb_mode_mixity(self.c, self.L)

    def to_dict(self) -> dict:
        return {
            "E": self.E, "G_Ic": self.G_Ic, "G_IIc": self.G_IIc,
            "eta": self.eta, "c": self.c, "L": self.L,
            "a_0": self.a_0, "B": self.B, "h": self.h,
            "n_steps": self.n_steps,
            "psi": self.mode_mixity(),
            "P_c_analytical": self.P_c_analytical,
            "P_c_sim": self.P_c_sim,
            "rel_error": self.rel_error,
        }
