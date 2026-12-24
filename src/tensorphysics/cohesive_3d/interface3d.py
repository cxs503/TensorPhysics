"""Zero-thickness 3-D cohesive interface element (P364W3-N01).

Implements the *traction-separation* interface element used to model
delamination / debonding between two 3-D subdomains (composite plies, ice
layers, adhesive joints):

* a **bilinear** traction-separation law: linear elastic ramp
  ``T = K * delta`` followed by linear softening controlled by a scalar
  damage ``D``, and complete failure when the total energy release rate
  reaches the B-K mixed-mode toughness ``G_c(psi)``;
* the **Benzeggagh-Kenane** mixed-mode criterion
  ``G_c = G_Ic + (G_IIc - G_Ic) * (G_II / G_T)**eta`` with the combined
  shear (mode II + mode III) contribution;
* a **4-node quadrilateral** interface surface in 3-D with **2x2 Gauss**
  quadrature (the standard integration for a cohesive interface, which
  avoids the locking of a 1-point rule).

The element is deliberately backend-neutral (numpy only) and exposes the
three quantities a Newton solver needs: separation, traction and the
consistent tangent stiffness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

__all__ = [
    "Cohesive3DProperties",
    "Cohesive3DState",
    "Cohesive3DModel",
    "CohesiveInterface3D",
    "compute_mode_mixity",
]


# --------------------------------------------------------------------------- #
# Material / state
# --------------------------------------------------------------------------- #
@dataclass
class Cohesive3DProperties:
    """Material properties of a 3-D cohesive interface.

    Attributes:
        K_n:  Initial normal (mode I) stiffness [Pa/m]
        K_s:  Initial shear (mode II) stiffness [Pa/m]
        K_t:  Initial shear (mode III) stiffness [Pa/m]
        sigma_max: Mode I peak traction [Pa]
        tau_max:   Mode II / III peak traction [Pa]
        G_Ic:   Mode I fracture toughness [J/m^2]
        G_IIc:  Mode II fracture toughness [J/m^2]
        G_IIIc: Mode III fracture toughness [J/m^2]
        eta:    B-K exponent (typically 1.0 .. 2.5)
    """
    K_n: float = 1e10
    K_s: float = 1e10
    K_t: float = 1e10
    sigma_max: float = 5e6
    tau_max: float = 5e6
    G_Ic: float = 200.0
    G_IIc: float = 600.0
    G_IIIc: float = 600.0
    eta: float = 1.5

    def __post_init__(self) -> None:
        for name, val in (
            ("K_n", self.K_n), ("K_s", self.K_s), ("K_t", self.K_t),
            ("sigma_max", self.sigma_max), ("tau_max", self.tau_max),
            ("G_Ic", self.G_Ic), ("G_IIc", self.G_IIc), ("G_IIIc", self.G_IIIc),
            ("eta", self.eta),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")

    @property
    def delta_n0(self) -> float:
        """Separation at damage initiation (pure mode I)."""
        return self.sigma_max / self.K_n

    @property
    def delta_s0(self) -> float:
        """Separation at damage initiation (pure mode II)."""
        return self.tau_max / self.K_s

    @property
    def delta_nf(self) -> float:
        """Separation at complete failure (pure mode I, bilinear)."""
        return 2.0 * self.G_Ic / self.sigma_max

    @property
    def delta_sf(self) -> float:
        """Separation at complete failure (pure mode II, bilinear)."""
        return 2.0 * self.G_IIc / self.tau_max


@dataclass
class Cohesive3DState:
    """State of a 3-D cohesive point at a load step.

    Attributes:
        delta_n / delta_s / delta_t: separation components [m]
        sigma_n / tau_s / tau_t:     traction components [Pa]
        damage:                      scalar damage D in [0, 1]
        delta_max:                   maximum effective separation [m]
        G_I / G_II / G_III:          mode energy release rates [J/m^2]
        G_T:                         total ERR [J/m^2]
        psi:                         combined shear mixity (G_II+G_III)/G_T
        G_c:                         B-K toughness at current mixity [J/m^2]
        failed:                      True when D >= 1
    """
    delta_n: float = 0.0
    delta_s: float = 0.0
    delta_t: float = 0.0
    sigma_n: float = 0.0
    tau_s: float = 0.0
    tau_t: float = 0.0
    damage: float = 0.0
    delta_max: float = 0.0
    G_I: float = 0.0
    G_II: float = 0.0
    G_III: float = 0.0
    G_T: float = 0.0
    psi: float = 0.0
    G_c: float = 0.0
    failed: bool = False


def compute_mode_mixity(G_I: float, G_II: float, G_III: float = 0.0) -> float:
    """Combined shear mixity ``psi = (G_II + G_III) / (G_I + G_II + G_III)``.

    Returns 0 for a pure mode-I state and 1 for a pure shear state.
    """
    G_T = G_I + G_II + G_III
    if G_T <= 1e-30:
        return 0.0
    return float(np.clip((G_II + G_III) / G_T, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Constitutive model
# --------------------------------------------------------------------------- #
class Cohesive3DModel:
    """Bilinear traction-separation law with the B-K mixed-mode criterion.

    The model operates on the *effective* separation
    ``delta_eff = sqrt(<delta_n>^2 + delta_s^2 + delta_t^2)`` (Macaulay
    bracket on the normal opening) and uses the B-K toughness
    ``G_c(psi)`` for the current mixity to define the failure separation.
    Damage is irreversible (``delta_max`` is tracked).
    """

    def __init__(self, props: Optional[Cohesive3DProperties] = None) -> None:
        self.props = props or Cohesive3DProperties()

    # ------------------------------------------------------------------
    def _effective_toughness(self, psi: float) -> float:
        """B-K toughness for the combined shear mixity ``psi``."""
        p = self.props
        # Mode III is folded into the mode-II branch of the B-K law
        # (G_IIc is the shear toughness; if G_IIIc differs we use the
        #  weighted mean of the two shear toughnesses).
        G_shear = 0.5 * (p.G_IIc + p.G_IIIc)
        return p.G_Ic + (G_shear - p.G_Ic) * (psi ** p.eta)

    # ------------------------------------------------------------------
    def compute_traction(
        self,
        delta_n: float,
        delta_s: float,
        delta_t: float,
        delta_max_prev: float = 0.0,
        damage_prev: float = 0.0,
    ) -> Cohesive3DState:
        """Evaluate the traction for a given separation (monotonic step).

        Args:
            delta_n: normal separation [m] (positive = opening)
            delta_s: first shear separation [m]
            delta_t: second shear separation [m]
            delta_max_prev: previous maximum effective separation [m]
            damage_prev: previous damage

        Returns:
            Cohesive3DState with tractions, damage and ERRs.
        """
        p = self.props
        dn = max(delta_n, 0.0)
        delta_eff = float(np.sqrt(dn * dn + delta_s * delta_s + delta_t * delta_t))

        # Mode energy release rates (elastic, before damage)
        G_I = 0.5 * p.K_n * dn * dn
        G_II = 0.5 * p.K_s * delta_s * delta_s
        G_III = 0.5 * p.K_t * delta_t * delta_t
        G_T = G_I + G_II + G_III
        psi = compute_mode_mixity(G_I, G_II, G_III)
        G_c = self._effective_toughness(psi)

        # Effective initiation / failure separations for the current mixity
        # (quadratic stress initiation, bilinear softening in effective space)
        if delta_eff > 1e-30:
            beta_n = dn / delta_eff
            beta_s = abs(delta_s) / delta_eff
            beta_t = abs(delta_t) / delta_eff
        else:
            beta_n, beta_s, beta_t = 1.0, 0.0, 0.0

        K_eff = float(np.sqrt(
            (p.K_n * beta_n) ** 2 + (p.K_s * beta_s) ** 2 + (p.K_t * beta_t) ** 2
        ))
        if K_eff < 1e-12:
            K_eff = p.K_n
        sigma_eff = float(np.sqrt(
            (p.sigma_max * beta_n) ** 2 + (p.tau_max * beta_s) ** 2
            + (p.tau_max * beta_t) ** 2
        ))
        if sigma_eff < 1e-12:
            sigma_eff = p.sigma_max

        delta_0 = sigma_eff / K_eff
        delta_f = 2.0 * G_c / sigma_eff

        # Irreversible damage
        delta_max = max(delta_eff, delta_max_prev)
        if delta_max <= delta_0:
            damage = 0.0
        elif delta_max >= delta_f:
            damage = 1.0
        else:
            damage = (delta_max - delta_0) / (delta_f - delta_0)
        damage = max(damage, damage_prev)

        # Tractions (compression keeps the full normal stiffness)
        if delta_n > 0:
            sigma_n = (1.0 - damage) * p.K_n * delta_n
        else:
            sigma_n = p.K_n * delta_n  # negative = compression, no damage
        tau_s = (1.0 - damage) * p.K_s * delta_s
        tau_t = (1.0 - damage) * p.K_t * delta_t

        return Cohesive3DState(
            delta_n=delta_n,
            delta_s=delta_s,
            delta_t=delta_t,
            sigma_n=sigma_n,
            tau_s=tau_s,
            tau_t=tau_t,
            damage=damage,
            delta_max=delta_max,
            G_I=G_I,
            G_II=G_II,
            G_III=G_III,
            G_T=G_T,
            psi=psi,
            G_c=G_c,
            failed=damage >= 1.0 - 1e-12,
        )

    # ------------------------------------------------------------------
    def tangent_stiffness(
        self,
        delta_n: float,
        delta_s: float,
        delta_t: float,
        damage: float = 0.0,
    ) -> np.ndarray:
        """Consistent 3x3 tangent ``dT/ddelta`` [Pa/m].

        The tangent is the secant of the damaged bilinear law:
        ``K_tan = (1 - D) * K`` in the elastic / softening branch and
        ``0`` after complete failure (compression keeps ``K_n``).
        """
        p = self.props
        if damage >= 1.0 - 1e-12:
            return np.zeros((3, 3))
        K = np.diag([(1.0 - damage) * p.K_n, (1.0 - damage) * p.K_s,
                     (1.0 - damage) * p.K_t])
        if delta_n < 0:
            K[0, 0] = p.K_n  # compression branch
        return K


# --------------------------------------------------------------------------- #
# 4-node quadrilateral interface element in 3-D
# --------------------------------------------------------------------------- #
_GAUSS2 = np.array([
    [-1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)],
    [1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)],
    [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
    [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
])
_GAUSS2_W = np.array([1.0, 1.0, 1.0, 1.0])


def _shape4(xi: float, eta: float) -> np.ndarray:
    """Bilinear shape functions of the 4-node quadrilateral."""
    return np.array([
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    ])


class CohesiveInterface3D:
    """Zero-thickness 4-node quadrilateral cohesive interface in 3-D.

    The element connects a *top* face (nodes ``top``, 4x3) and a *bottom*
    face (nodes ``bottom``, 4x3).  The separation at a Gauss point is the
    interpolated displacement jump ``delta = u_top - u_bottom`` projected
    onto the local frame ``(n, s, t)`` built from the element geometry.

    Integration: 2x2 Gauss on the reference square (the standard rule for
    a cohesive interface, avoiding the locking of a 1-point rule).
    """

    def __init__(
        self,
        top: np.ndarray,
        bottom: np.ndarray,
        model: Optional[Cohesive3DModel] = None,
    ) -> None:
        self.top = np.asarray(top, dtype=float)
        self.bottom = np.asarray(bottom, dtype=float)
        if self.top.shape != (4, 3) or self.bottom.shape != (4, 3):
            raise ValueError("top/bottom must be (4, 3) node arrays")
        self.model = model or Cohesive3DModel()
        self._local_frame()

    # ------------------------------------------------------------------
    def _local_frame(self) -> None:
        """Build the local (n, s, t) frame from the element mid-plane."""
        mid = 0.5 * (self.top + self.bottom)
        # tangent vectors along the two reference directions
        t1 = mid[1] - mid[0]   # xi direction
        t2 = mid[3] - mid[0]   # eta direction
        n = np.cross(t1, t2)
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-30:
            raise ValueError("degenerate interface element (zero area)")
        self._n = n / n_norm
        self._s = t1 / max(float(np.linalg.norm(t1)), 1e-30)
        self._t = np.cross(self._n, self._s)
        self._t /= max(float(np.linalg.norm(self._t)), 1e-30)

    # ------------------------------------------------------------------
    @property
    def area(self) -> float:
        """Element area [m^2] (2x2 Gauss, constant-Jacobian approximation)."""
        A = 0.0
        for xi, eta in _GAUSS2:
            dxi = mid_deriv(self.top, self.bottom, xi, eta, 0)
            deta = mid_deriv(self.top, self.bottom, xi, eta, 1)
            J = np.cross(dxi, deta)
            A += float(np.linalg.norm(J))
        return A  # sum of |J| * w (w = 1 for the 2x2 rule)

    # ------------------------------------------------------------------
    def separation_at(self, u_top: np.ndarray, u_bottom: np.ndarray,
                      xi: float, eta: float) -> np.ndarray:
        """Interpolated displacement jump at a Gauss point [m]."""
        N = _shape4(xi, eta)
        jump = np.zeros(3)
        for i in range(4):
            jump += N[i] * (u_top[i] - u_bottom[i])
        # project onto the local frame
        return np.array([
            float(np.dot(jump, self._n)),
            float(np.dot(jump, self._s)),
            float(np.dot(jump, self._t)),
        ])

    # ------------------------------------------------------------------
    def integrate_traction(
        self,
        u_top: np.ndarray,
        u_bottom: np.ndarray,
        delta_max_prev: float = 0.0,
        damage_prev: float = 0.0,
    ) -> Tuple[np.ndarray, Cohesive3DState]:
        """Integrate the traction over the 2x2 Gauss points.

        Returns:
            (resultant force vector [6], averaged state)
        """
        f = np.zeros(8)  # 4 top + 4 bottom nodes
        state_avg = Cohesive3DState()
        for xi, eta in _GAUSS2:
            dxi = mid_deriv(self.top, self.bottom, xi, eta, 0)
            deta = mid_deriv(self.top, self.bottom, xi, eta, 1)
            J = float(np.linalg.norm(np.cross(dxi, deta)))
            N = _shape4(xi, eta)
            sep = self.separation_at(u_top, u_bottom, xi, eta)
            st = self.model.compute_traction(
                sep[0], sep[1], sep[2], delta_max_prev, damage_prev
            )
            T = np.array([st.sigma_n, st.tau_s, st.tau_t])
            # distribute to the 8 nodes (4 top + 4 bottom, opposite signs)
            for i in range(4):
                f[i] += N[i] * T[0] * J
                f[i + 4] -= N[i] * T[0] * J
            # accumulate average state
            state_avg.delta_n += sep[0] / 4.0
            state_avg.delta_s += sep[1] / 4.0
            state_avg.delta_t += sep[2] / 4.0
            state_avg.sigma_n += st.sigma_n / 4.0
            state_avg.tau_s += st.tau_s / 4.0
            state_avg.tau_t += st.tau_t / 4.0
            state_avg.damage = max(state_avg.damage, st.damage)
            state_avg.G_I += st.G_I / 4.0
            state_avg.G_II += st.G_II / 4.0
            state_avg.G_III += st.G_III / 4.0
            state_avg.G_T += st.G_T / 4.0
            state_avg.psi += st.psi / 4.0
            state_avg.G_c += st.G_c / 4.0
            state_avg.failed = state_avg.failed or st.failed
        return f, state_avg


def mid_deriv(
    top: np.ndarray,
    bottom: np.ndarray,
    xi: float,
    eta: float,
    which: int,
) -> np.ndarray:
    """Derivative of the mid-plane with respect to xi (0) or eta (1)."""
    mid = 0.5 * (top + bottom)
    if which == 0:
        # d/dxi: (1-eta)/4*(m1-m0) + (1+eta)/4*(m2-m3)
        return 0.25 * (mid[1] - mid[0]) * (1.0 - eta) + 0.25 * (mid[2] - mid[3]) * (1.0 + eta)
    # d/deta: (1-xi)/4*(m3-m0) + (1+xi)/4*(m2-m1)
    return 0.25 * (mid[3] - mid[0]) * (1.0 - xi) + 0.25 * (mid[2] - mid[1]) * (1.0 + xi)
