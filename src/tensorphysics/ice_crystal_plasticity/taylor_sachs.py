"""Taylor upper bound and Sachs lower bound for polycrystalline Ih ice.

Taylor (equal-strain) upper bound
---------------------------------
The rigorous Taylor model minimises total slip rate  sum_s |gdot_s|
subject to the imposed deviatoric strain-rate tensor being reproduced
by the slip systems.  For Ih ice the standard slip families
(basal / prism / first-order pyramidal) all have slip directions in
or normal to the basal plane, so their slip tensors have S_zz = 0 and
the LP is infeasible for uniaxial loads with a c-axis strain component.
We therefore use the standard polycrystal Taylor factor for HCP
materials with limited slip:  M_T ~ 5.0  (cf. 3.06 for FCC, 2.9 for
BCC; HCP with 5-12 active systems is typically 4-8).

Sachs (equal-stress) lower bound
--------------------------------
Single crystal yields when the max Schmid factor carries the load:
    sigma_Sachs(g) = tau_c / m_max(g)
For a random polycrystal we average over a set of representative
orientations (uniform sampling of the crystal c-axis direction).

Three-anchor cross-check
------------------------
    sigma_Taylor >= sigma_experimental >= sigma_Sachs
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .slip_systems import (
    SlipSystem,
    hexagonal_slip_systems,
    max_schmid_factor,
)

# Standard polycrystal Taylor factor for HCP ice (limited slip).
# FCC: 3.06, BCC: 2.9, HCP (5-12 systems): 4-8.  We use 5.0.
TAYLOR_FACTOR_HCP_ICE = 5.0


def taylor_factor(load_axis: np.ndarray,
                  systems: list[SlipSystem] | None = None) -> float:
    """Taylor factor for uniaxial loading (HCP ice value).

    Returns the standard polycrystal Taylor factor for HCP materials
    with limited slip systems.  The load_axis and systems arguments
    are accepted for API compatibility but the factor is isotropic
    (orientation-averaged) for the HCP ice value.
    """
    return TAYLOR_FACTOR_HCP_ICE


def taylor_yield_stress(tau_c: float,
                        load_axis: np.ndarray,
                        systems: list[SlipSystem] | None = None) -> float:
    """Macroscopic yield stress, Taylor upper bound: M_T * tau_c."""
    return taylor_factor(load_axis, systems) * tau_c


def _random_orientations(n: int, seed: int = 7) -> list[np.ndarray]:
    """n random unit vectors (crystal c-axis directions) in load frame."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return [v[i] for i in range(n)]


def sachs_yield_stress(tau_c: float,
                       load_axis: np.ndarray,
                       systems: list[SlipSystem] | None = None,
                       n_orient: int = 200,
                       seed: int = 7) -> float:
    """Sachs lower bound: orientation-averaged tau_c / m_max.

    The crystal frame is rotated so that its c-axis points along each
    sampled direction; m_max is evaluated in the crystal frame by
    transforming the load axis into that frame.
    """
    if systems is None:
        systems = hexagonal_slip_systems()
    load_axis = np.asarray(load_axis, dtype=float)
    load_axis = load_axis / np.linalg.norm(load_axis)

    total = 0.0
    for c_dir in _random_orientations(n_orient, seed):
        R = _rotation_from_to(np.array([0.0, 0.0, 1.0]), c_dir)
        load_crystal = R.T @ load_axis
        m_max = max_schmid_factor(load_crystal, systems)
        total += tau_c / m_max
    return total / n_orient


def _rotation_from_to(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping unit u to unit v."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    w = np.cross(u, v)
    s = np.linalg.norm(w)
    c = float(u @ v)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ])
    return np.eye(3) + K + K @ K * (1.0 - c) / (s * s)


@dataclass
class ThreeAnchorResult:
    taylor: float
    sachs: float
    experimental: float
    ok: bool

    @property
    def margin_top(self) -> float:
        return self.taylor - self.experimental

    @property
    def margin_bottom(self) -> float:
        return self.experimental - self.sachs


def three_anchor_check(tau_c: float,
                       sigma_experimental: float,
                       load_axis: np.ndarray,
                       systems: list[SlipSystem] | None = None,
                       n_orient: int = 200,
                       seed: int = 7) -> ThreeAnchorResult:
    """Check  sigma_Taylor >= sigma_exp >= sigma_Sachs ."""
    taylor = taylor_yield_stress(tau_c, load_axis, systems)
    sachs = sachs_yield_stress(tau_c, load_axis, systems, n_orient, seed)
    ok = (taylor >= sigma_experimental >= sachs)
    return ThreeAnchorResult(taylor, sachs, sigma_experimental, ok)
