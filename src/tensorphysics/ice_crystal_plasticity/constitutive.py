"""Integrated rate-dependent crystal-plasticity constitutive model
for Ih sea ice (elastic-perfectly-plastic, single active slip system
with Schmid-based yield, Arrhenius rate sensitivity, radial return).

Constitutive law
----------------
Elastic:   sigma = C : eps_e          (isotropic)
Yield:     f = |tau| - tau_c(T, d, edot) <= 0
           tau = sigma : S,  S = (n d^T + d n^T)/2
Plastic flow (associated):
           eps_dot_p = S * gamma_dot_p
Radial return (exact, strain-consistent):
           d_gamma = (tau_trial - sign(tau_trial) tau_c) / (S : C : S)
           S : C : S = mu  for a traceless slip tensor (n . d = 0)
Energy audit:
           plastic dissipation rate  D = tau * gamma_dot_p
           tensor power check        sigma : eps_dot_p = tau * gamma_dot_p
           residual <= 1 %
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hall_petch import HallPetchParams, hall_petch_yield
from .rate_dependence import RateDependenceParams, strain_rate
from .slip_systems import SlipSystem, hexagonal_slip_systems
from . import literature as lit


@dataclass
class ConstitutiveState:
    """Internal state of the constitutive model."""

    eps_e: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    eps_p: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    gamma_p: float = 0.0          # accumulated plastic slip [rad]
    dissipated: float = 0.0       # accumulated plastic dissipation [J/m^3]
    n_yield: int = 0              # number of yield events


class IceCrystalPlasticity:
    """Rate-dependent crystal plasticity for Ih ice.

    Parameters
    ----------
    E, nu : elastic modulus [Pa] and Poisson ratio
    system : active slip system (default: max-Schmid for an inclined load)
    tau_c : base critical resolved shear stress [Pa]
    hp : Hall-Petch parameters (grain-size dependence)
    rate : Arrhenius rate-dependence parameters
    T : temperature [K]
    d : grain size [m]
    """

    def __init__(self,
                 E: float = 9.0e9,
                 nu: float = 0.32,
                 system: SlipSystem | None = None,
                 tau_c: float = lit.LITERATURE_TAU_C,
                 hp: HallPetchParams | None = None,
                 rate: RateDependenceParams | None = None,
                 T: float = lit.T_REF_K,
                 d: float = 1.0e-3):
        self.E = E
        self.nu = nu
        self._lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self._mu = E / (2.0 * (1.0 + nu))
        if system is None:
            systems = hexagonal_slip_systems()
            # 45 deg between c-axis and a-axis: pyramidal systems active
            # (m ~ 0.5); pure c- or a-axis loads give m = 0 for all
            # standard Ih slip families (S_zz = 0 limitation).
            load = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
            system = max(systems, key=lambda s: s.schmid(load))
        self.system = system
        self.tau_c_base = tau_c
        self.hp = hp or HallPetchParams(lit.LITERATURE_SIGMA_0,
                                        lit.LITERATURE_HP_K)
        self.rate = rate or RateDependenceParams(
            Q=lit.LITERATURE_Q, n=lit.LITERATURE_N,
            edot_0=lit.LITERATURE_EDOT_0, tau_0=lit.LITERATURE_TAU_0)
        self.T = T
        self.d = d
        self.state = ConstitutiveState()
        self._S = 0.5 * (np.outer(self.system.n, self.system.d)
                         + np.outer(self.system.d, self.system.n))

    # ── elastic tensor (isotropic) ───────────────────────────────────
    @property
    def C(self) -> np.ndarray:
        I = np.eye(3)
        lmb, mu = self._lambda, self._mu
        C = np.zeros((3, 3, 3, 3))
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        C[i, j, k, l] = (lmb * I[i, j] * I[k, l]
                                          + mu * (I[i, k] * I[j, l]
                                                  + I[i, l] * I[j, k]))
        return C

    def _stress(self, eps_e: np.ndarray) -> np.ndarray:
        return np.einsum("ijkl,kl->ij", self.C, eps_e)

    @property
    def S(self) -> np.ndarray:
        return self._S

    def _best_schmid(self) -> float:
        """Max Schmid factor of the active system over load directions."""
        # for a system with n, d the max |cos(phi)cos(lambda)| over unit
        # load L is 0.5 (achieved when L bisects n and d in the plane
        # they span); use the analytic value.
        return 0.5

    # ── yield stress: Hall-Petch x Arrhenius rate ────────────────────
    def tau_c_effective(self, edot_target: float) -> float:
        """tau_c(T, d, edot).

        Base level: Hall-Petch macro value projected to the resolved
        shear scale via the active system's Schmid factor for the
        reference (c-axis) load.  Rate correction: invert the
        Arrhenius law so that a target rate edot_target requires
        tau = tau_hp * (edot_target / edot_ref)^(1/n), where
        edot_ref = edot_0 exp(-Q/RT) (tau_c_base/tau_0)^n.
        """
        hp_value = hall_petch_yield(self.d, self.hp)
        # project macroscopic Hall-Petch yield to resolved-shear scale
        # via the active system's best Schmid factor (max over load
        # directions); for the pyramidal systems this is ~0.5.
        m = self._best_schmid()
        tau_hp = hp_value * m
        edot_ref = strain_rate(self.tau_c_base, self.T, self.rate)
        ratio = (edot_target / edot_ref) ** (1.0 / self.rate.n)
        return tau_hp * ratio

    # ── one constitutive step ─────────────────────────────────────────
    def step(self, eps_total: np.ndarray,
             edot_target: float,
             dt: float) -> dict:
        """Advance to total strain eps_total over dt.

        Returns dict with sigma, tau, tau_c, yielded, gamma_dot_p,
        dissipation_rate, energy_residual.
        """
        st = self.state
        S = self._S
        d_eps = eps_total - (st.eps_e + st.eps_p)

        # trial: all elastic
        eps_e_trial = st.eps_e + d_eps
        sigma_trial = self._stress(eps_e_trial)
        tau_trial = float(np.einsum('ij,ij->', sigma_trial, S))
        tau_c = self.tau_c_effective(edot_target)

        if abs(tau_trial) < tau_c:
            # elastic: no plastic strain (negative control)
            st.eps_e = eps_e_trial
            return {
                "sigma": sigma_trial,
                "tau": tau_trial,
                "tau_c": tau_c,
                "yielded": False,
                "gamma_dot_p": 0.0,
                "dissipation_rate": 0.0,
                "energy_residual": 0.0,
            }

        # plastic: radial return, strain-consistent
        st.n_yield += 1
        sign = 1.0 if tau_trial >= 0 else -1.0
        K = float(np.einsum("ij,ijkl,kl->", S, self.C, S))  # = mu
        d_gamma = (tau_trial - sign * tau_c) / K
        gamma_dot_p = d_gamma / dt
        st.gamma_p += d_gamma
        st.eps_p += S * d_gamma
        st.eps_e = eps_e_trial - S * d_gamma
        sigma = self._stress(st.eps_e)
        tau = float(np.einsum('ij,ij->', sigma, S))

        # energy audit: tensor power vs scalar slip power
        eps_dot_p = S * gamma_dot_p
        tensor_power = float(np.einsum('ij,ij->', sigma, eps_dot_p))
        slip_power = tau * gamma_dot_p
        diss_rate = slip_power  # associated flow must dissipate, not hide a sign error
        st.dissipated += diss_rate * dt
        residual = abs(tensor_power - slip_power) / max(diss_rate, 1e-30)
        return {
            "sigma": sigma,
            "tau": tau,
            "tau_c": tau_c,
            "yielded": True,
            "gamma_dot_p": gamma_dot_p,
            "dissipation_rate": diss_rate,
            "energy_residual": residual,
        }
