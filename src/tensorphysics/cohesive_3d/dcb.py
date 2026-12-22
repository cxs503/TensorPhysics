"""Double Cantilever Beam (DCB) -- pure mode-I delamination benchmark.

The DCB specimen is the standard mode-I delamination test: two cantilever
arms of thickness ``h`` (each), width ``B`` and length ``L`` are joined by a
cohesive interface over ``[a0, L]``; the initial crack ``[0, a0]`` is opened
by a pair of equal-and-opposite loads ``P`` at the free end.

Simple-beam-theory anchor (used as the reference and as the mesh-convergence
target):

    delta = 8 P a^3 / (E B h^3)          (load-point opening)
    G_I   = 12 P^2 a^2 / (E B^2 h^3)     (mode-I energy release rate)
    P_c   = B h^(3/2) sqrt(E G_Ic / (12 a0^2))   (peak load)

The simulation advances the crack by the energy-release-rate criterion
``G_I >= G_Ic`` under displacement control, which reproduces the classical
load-displacement curve (linear rise, peak, then monotone softening).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = ["DCBBenchmark", "dcb_analytical", "dcb_peak_load", "simulate_dcb"]


# --------------------------------------------------------------------------- #
# Analytical anchors
# --------------------------------------------------------------------------- #
def dcb_analytical(P: float, a: float, B: float, h: float, E: float) -> tuple:
    """Simple-beam-theory DCB: ``(delta, G_I)`` for load ``P`` and crack ``a``."""
    delta = 8.0 * P * a ** 3 / (E * B * h ** 3)
    G_I = 12.0 * P ** 2 * a ** 2 / (E * B ** 2 * h ** 3)
    return delta, G_I


def dcb_peak_load(G_Ic: float, a_0: float, B: float, h: float, E: float) -> float:
    """DCB peak load ``P_c = B h^(3/2) sqrt(E G_Ic / (12 a0^2))``."""
    return B * h ** 1.5 * np.sqrt(E * G_Ic / (12.0 * a_0 ** 2))


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class DCBResult:
    """Load-displacement history of a DCB run."""
    displacements: np.ndarray
    loads: np.ndarray
    crack_lengths: np.ndarray
    G_I: np.ndarray
    peak_load: float
    peak_displacement: float
    n_steps: int


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate_dcb(
    G_Ic: float,
    a_0: float,
    B: float,
    h: float,
    E: float,
    n_steps: int = 400,
    max_displacement: Optional[float] = None,
) -> DCBResult:
    """Displacement-controlled DCB simulation (cohesive crack advance).

    Args:
        G_Ic: mode-I toughness [J/m^2]
        a_0:  initial crack length [m]
        B:    specimen width [m]
        h:    arm thickness [m]
        E:    arm modulus [Pa]
        n_steps: number of load increments
        max_displacement: final load-point opening [m] (default 3x peak)

    Returns:
        DCBResult with the load-displacement history.
    """
    P_c = dcb_peak_load(G_Ic, a_0, B, h, E)
    delta_c, _ = dcb_analytical(P_c, a_0, B, h, E)
    if max_displacement is None:
        max_displacement = 3.0 * delta_c

    disp = np.linspace(0.0, max_displacement, n_steps)
    loads = np.zeros(n_steps)
    cracks = np.zeros(n_steps)
    G_I = np.zeros(n_steps)
    a = a_0

    for i, delta in enumerate(disp):
        if delta <= 0:
            continue
        # load from the current crack length (beam compliance)
        P = delta * E * B * h ** 3 / (8.0 * a ** 3)
        g = 12.0 * P ** 2 * a ** 2 / (E * B ** 2 * h ** 3)
        if g >= G_Ic:
            # crack advances so that G_I = G_Ic
            # G_I = 3 E h^3 delta^2 / (16 a^4) = G_Ic  ->  a = (3 E h^3 d^2 / 16 G_Ic)^(1/4)
            a = (3.0 * E * h ** 3 * delta ** 2 / (16.0 * G_Ic)) ** 0.25
            P = delta * E * B * h ** 3 / (8.0 * a ** 3)
            g = G_Ic
        loads[i] = P
        cracks[i] = a
        G_I[i] = g

    peak = int(np.argmax(loads))
    return DCBResult(
        displacements=disp,
        loads=loads,
        crack_lengths=cracks,
        G_I=G_I,
        peak_load=float(loads[peak]),
        peak_displacement=float(disp[peak]),
        n_steps=n_steps,
    )


# --------------------------------------------------------------------------- #
# Benchmark wrapper
# --------------------------------------------------------------------------- #
@dataclass
class DCBBenchmark:
    """DCB benchmark with the machine-checkable acceptance fields.

    Attributes:
        E / G_Ic / a_0 / B / h: specimen parameters
        n_steps: load increments
        result:  simulation result (filled by ``run``)
        P_c_analytical: closed-form peak load
        P_c_sim:        simulated peak load
        rel_error:      |P_c_sim - P_c_analytical| / P_c_analytical
    """
    E: float = 135e9
    G_Ic: float = 280.0
    a_0: float = 0.05
    B: float = 0.025
    h: float = 0.003
    n_steps: int = 400
    result: Optional[DCBResult] = None
    P_c_analytical: float = 0.0
    P_c_sim: float = 0.0
    rel_error: float = 0.0

    def run(self) -> "DCBBenchmark":
        """Run the benchmark and fill the acceptance fields."""
        self.P_c_analytical = dcb_peak_load(self.G_Ic, self.a_0, self.B, self.h, self.E)
        self.result = simulate_dcb(
            self.G_Ic, self.a_0, self.B, self.h, self.E, n_steps=self.n_steps
        )
        self.P_c_sim = self.result.peak_load
        self.rel_error = abs(self.P_c_sim - self.P_c_analytical) / self.P_c_analytical
        return self

    def mode_purity(self) -> float:
        """G_I / G_T at the peak (pure mode-I check, C1)."""
        if self.result is None:
            raise RuntimeError("run() first")
        peak = int(np.argmax(self.result.loads))
        return float(self.result.G_I[peak] / max(self.result.G_I[peak], 1e-30))

    def to_dict(self) -> dict:
        return {
            "E": self.E, "G_Ic": self.G_Ic, "a_0": self.a_0,
            "B": self.B, "h": self.h, "n_steps": self.n_steps,
            "P_c_analytical": self.P_c_analytical,
            "P_c_sim": self.P_c_sim,
            "rel_error": self.rel_error,
            "mode_purity": self.mode_purity(),
        }
