"""Hexagonal (Ih) ice slip systems and Schmid factor.

Crystal frame: a1 = (1,0,0), a2 = (-1/2, sqrt(3)/2, 0), c = (0,0,1).
Slip families (Schulson 1999; Ristow 2000):

  - basal     {0001}<11-20>   3 systems
  - prism     {10-10}<0001>   3 systems
  - pyramidal {10-11}<11-20> 12 systems (6 planes x 2 sign variants)

The (10-11) plane normal in Cartesian (a = 1) is
    n = a1* + c* = (1, 1/sqrt(3), 1/(c/a))
which is tilted ~29 deg from the basal plane for ice (c/a = 1.577).
The <11-20> direction lying in the (10-11) plane is a2; rotating both
by 60 deg increments about c generates the full {10-11}<11-20> family.

Schmid factor for uniaxial load along unit vector L:
    m_s = | (L . n_s) * (L . d_s) | = |cos(phi) cos(lambda)|
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ── crystal frame unit vectors ─────────────────────────────────────────
A1 = np.array([1.0, 0.0, 0.0])
A2 = np.array([-0.5, math.sqrt(3.0) / 2.0, 0.0])
A3 = np.array([-0.5, -math.sqrt(3.0) / 2.0, 0.0])
C = np.array([0.0, 0.0, 1.0])

# c/a for Ih ice (a = 0.452 nm, c = 0.713 nm)
C_OVER_A = 0.713 / 0.452

_BASAL_DIRS = (A1, A2, A3)


@dataclass(frozen=True)
class SlipSystem:
    """One slip system: unit plane normal n, unit slip direction d."""

    name: str
    family: str          # 'basal' | 'prism' | 'pyramidal'
    n: np.ndarray        # unit plane normal
    d: np.ndarray        # unit slip direction

    def schmid(self, load_dir: np.ndarray) -> float:
        """|cos(phi) cos(lambda)| for uniaxial load along load_dir."""
        load_dir = np.asarray(load_dir, dtype=float)
        load_dir = load_dir / np.linalg.norm(load_dir)
        return abs(float(load_dir @ self.n) * (load_dir @ self.d))


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _rot_z(ang: float) -> np.ndarray:
    ca, sa = math.cos(ang), math.sin(ang)
    return np.array([[ca, -sa, 0.0],
                     [sa, ca, 0.0],
                     [0.0, 0.0, 1.0]])


def _pyramidal_base() -> tuple[np.ndarray, np.ndarray]:
    """(10-11) plane normal and its in-plane <11-20> direction (a2)."""
    n = _unit(np.array([1.0, 1.0 / math.sqrt(3.0), 1.0 / C_OVER_A]))
    d = _unit(A2)
    return n, d


def hexagonal_slip_systems(include_pyramidal: bool = True) -> list[SlipSystem]:
    """Build the Ih-ice slip system list (18 systems with pyramidal)."""
    systems: list[SlipSystem] = []

    # basal {0001}<11-20>: normal = c, directions = 3 in-plane <11-20>
    for i, d in enumerate(_BASAL_DIRS):
        systems.append(SlipSystem(f"basal_{i}", "basal", _unit(C), _unit(d)))

    # prism {10-10}<0001>: normals = 3 in-plane <10-10>, direction = c
    for i, n in enumerate(_BASAL_DIRS):
        systems.append(SlipSystem(f"prism_{i}", "prism", _unit(n), _unit(C)))

    if include_pyramidal:
        n0, d0 = _pyramidal_base()
        for k in range(6):
            R = _rot_z(k * math.pi / 3.0)
            n = R @ n0
            d = R @ d0
            systems.append(SlipSystem(f"pyra_{k}", "pyramidal", n, d))
            # opposite-normal variant (same physical system, sign handled
            # by the LP; included so the family count matches the
            # standard 12-system {10-11}<11-20> convention)
            systems.append(SlipSystem(f"pyra_{k}b", "pyramidal", -n, d))
    return systems


def schmid_factor(system: SlipSystem, load_dir: np.ndarray) -> float:
    """m = |cos(phi) cos(lambda)| for one system under uniaxial load."""
    return system.schmid(load_dir)


def max_schmid_factor(load_dir: np.ndarray,
                      systems: list[SlipSystem] | None = None) -> float:
    """Max |Schmid| over all systems (Sachs single-crystal factor)."""
    if systems is None:
        systems = hexagonal_slip_systems()
    return max(s.schmid(load_dir) for s in systems)
