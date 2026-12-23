"""End-to-end ice-navigation chain: ``R_ice -> R_total -> V_ice -> CII``.

The chain is a *deterministic* closed-form model (no fitted surrogate, no
random term) that maps a vector of physical inputs to the three end-to-end
quantities of interest:

* ``R_ice``   -- Lindqvist (1989) level-ice three-component resistance
  (crushing + bending + submersion), optionally modulated by the brash-ice
  concentration response ``D(c)`` of the n05 node;
* ``V_ice``   -- the *achievable* speed, i.e. the root of the
  resistance-thrust power balance ``P_req(V) = R_total(V) V / eta_D``
  against the installed shaft power;
* ``CII``     -- the IMO Carbon Intensity Indicator
  ``CII = P_req(V_ice) * SFC * CF / (DWT * V_ice)`` [g CO2 / (t nm)].

Uncertainty is *not* part of the chain: it is injected by the propagation
layer (:mod:`tensorphysics.ice_accuracy_budget.propagate`) through the
``inputs`` mapping.  The chain itself only consumes the nominal values and
returns the stage-resolved breakdown needed by the attribution table.

Input names (the chain's own vocabulary; the propagation layer maps the
9047-artifact names onto these -- see ``CHAIN_INPUT_MAP`` in
:mod:`tensorphysics.ice_accuracy_budget.propagate`):

* ``h``             -- ice thickness [m]
* ``sigma_b_MPa``   -- flexural strength [MPa]
* ``mu``            -- steel/ice friction [-]
* ``c``             -- brash-ice concentration [0, 1]
* ``eps_lindqvist`` -- Lindqvist model-form error (multiplicative) [-]
* ``eps_conc``      -- concentration-response error (multiplicative) [-]
* ``eps_openwater`` -- open-water (Holtrop) model-form error [-]
* ``eps_prop``      -- propulsion model-form error (on ``eta_D``) [-]
* ``eta_D``         -- quasi-propulsive efficiency (optional override)

Units: SI throughout (m, s, N, W), except ``_MW`` (megawatt), ``_kn``
(knots) and ``CII`` (g CO2 / (t nm)).

References
----------
* Lindqvist, G. (1989) "A straightforward method for calculation of ice
  resistance of ships", POAC'89, Lulea, Vol. 2, 722-735.
* Holtrop, J. & Mennen, G.G.J. (1984) "An approximate power prediction
  method", International Shipbuilding Progress 31, 166-170.
* IMO MEPC.308(73) -- carbon factor for HFO, CII reference lines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# physical constants (all traceable to the 9047 artifact registry)
# ---------------------------------------------------------------------------

G = 9.80665  # m/s^2
RHO_ICE = 900.0  # kg/m^3 (Timco & Weeks 2010)
RHO_WATER = 1025.0  # kg/m^3
K_CB = 4.0  # sigma_c = K_CB * sigma_b (m1720 / m9867 audit kernel)
CF_HFO = 3.114  # g CO2 / g fuel (MEPC.308(73))
SFC_DIESEL = 175.0  # g fuel / kWh (typical 2-stroke)
KN_TO_MS = 0.514444  # m/s per knot


@dataclass(frozen=True)
class ChainConfig:
    """Reference ship + operating point of the ice-navigation chain.

    The defaults are the PC6 reference hull of the ice-resistance module
    (``tensorphysics.ice.resistance.ShipGeometry``) with an installed power
    of 22 MW and a deadweight of 14 700 t (0.7 x displacement), which is the
    operating point used by the campaign-9047 resistance benchmark.
    """

    # -- hull --------------------------------------------------------------
    L_pp: float = 150.0  # m
    B: float = 24.0  # m
    T: float = 8.5  # m
    Cb: float = 0.70
    bow_angle_deg: float = 30.0  # waterline half-angle phi (deg)
    flare_deg: float = 25.0  # bow-plating flare angle alpha (deg)
    displacement_t: float = 21000.0

    # -- propulsion --------------------------------------------------------
    P_installed_MW: float = 22.0  # installed shaft power
    eta_D: float = 0.55  # quasi-propulsive efficiency (0.45-0.65 band)
    DWT_t: float = 14700.0  # deadweight for CII

    # -- CII ---------------------------------------------------------------
    SFC_g_kWh: float = SFC_DIESEL
    CF_CO2: float = CF_HFO

    # -- ice state (nominal, replaced by the uncertainty sampler) -----------
    h_ice_m: float = 1.0  # level-ice / floe thickness
    sigma_b_MPa: float = 0.7  # flexural strength (Timco & Weeks mean)
    mu_hull: float = 0.15  # steel/ice friction
    c_conc: float = 0.5  # brash-ice concentration (clearing-regime point)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "L_pp_m": self.L_pp,
            "B_m": self.B,
            "T_m": self.T,
            "Cb": self.Cb,
            "bow_angle_deg": self.bow_angle_deg,
            "flare_deg": self.flare_deg,
            "displacement_t": self.displacement_t,
            "P_installed_MW": self.P_installed_MW,
            "eta_D": self.eta_D,
            "DWT_t": self.DWT_t,
            "SFC_g_kWh": self.SFC_g_kWh,
            "CF_CO2": self.CF_CO2,
            "h_ice_m": self.h_ice_m,
            "sigma_b_MPa": self.sigma_b_MPa,
            "mu_hull": self.mu_hull,
            "c_conc": self.c_conc,
        }


# ---------------------------------------------------------------------------
# the chain
# ---------------------------------------------------------------------------


class IceChain:
    """Deterministic ice-navigation chain (one evaluation per input vector).

    The chain is deliberately *stateless*: every method takes the full input
    vector (``h``, ``sigma_b_MPa``, ``mu``, ``c``, ``eps_lindqvist``,
    ``eps_conc``, ``eps_openwater``, ``eps_prop``, ``eta_D``) so that the
    propagation layer can call it with arbitrary samples without hidden
    state.  Missing inputs fall back to the ``ChainConfig`` nominal values.
    """

    def __init__(self, config: Optional[ChainConfig] = None):
        self.config = config or ChainConfig()
        # local imports keep the module light and the dependency explicit
        from ..ice.resistance import ShipGeometry  # noqa: PLC0415

        self._ship = ShipGeometry(
            name="ice_accuracy_budget_ref",
            L_pp=self.config.L_pp,
            B=self.config.B,
            T=self.config.T,
            bow_angle_deg=self.config.bow_angle_deg,
            flare_deg=self.config.flare_deg,
            displacement_t=self.config.displacement_t,
            installed_power_MW=self.config.P_installed_MW,
            eta_D=self.config.eta_D,
        )

    # -- stage 1: ice resistance -------------------------------------------
    def R_ice(
        self,
        V: float,
        *,
        h: Optional[float] = None,
        sigma_b_MPa: Optional[float] = None,
        mu: Optional[float] = None,
        c: Optional[float] = None,
        eps_lindqvist: float = 0.0,
        eps_conc: float = 0.0,
    ) -> Dict[str, float]:
        """Lindqvist (1989) + n05 concentration response at speed ``V``.

        ``sigma_c = K_CB * sigma_b`` (K_CB = 4, the m1720/m9867 audit
        relationship) and ``sigma_f = sigma_b``.  For ``c >= 1`` the intact
        level-ice branch is used; for ``0 <= c < 1`` the brash-ice branch
        (``D(c) * R_level + 4 c (1-c) R_floe_impact``) is used.  The
        concentration-response error ``eps_conc`` multiplies the ``D(c)``
        factor (the n05 interpolation-gate error).
        """
        from ..ice.resistance import (  # noqa: PLC0415
            brash_ice_resistance,
            level_ice_resistance,
        )

        h = self.config.h_ice_m if h is None else h
        sigma_b = self.config.sigma_b_MPa if sigma_b_MPa is None else sigma_b_MPa
        mu = self.config.mu_hull if mu is None else mu
        c = self.config.c_conc if c is None else c

        sigma_c = K_CB * sigma_b * 1e6
        sigma_f = sigma_b * 1e6
        if c >= 1.0 - 1e-12:
            r = level_ice_resistance(
                h,
                V,
                self._ship,
                sigma_c=sigma_c,
                sigma_f=sigma_f,
                mu=mu,
                strict=False,
            )
            return {
                "R_ice_N": r["R_total_N"] * (1.0 + eps_lindqvist),
                "R_crush_N": r["R_crush_N"] * (1.0 + eps_lindqvist),
                "R_break_N": r["R_break_N"] * (1.0 + eps_lindqvist),
                "R_sub_N": r["R_sub_N"] * (1.0 + eps_lindqvist),
                "state": "level",
                "D": 1.0,
            }
        r = brash_ice_resistance(
            h,
            V,
            c,
            self._ship,
            sigma_c=sigma_c,
            sigma_f=sigma_f,
            mu=mu,
            strict=False,
        )
        # concentration error multiplies the decay factor D(c)
        d_eff = r["decay_factor"] * (1.0 + eps_conc)
        r_ice = d_eff * r["R_level_N"] + 4.0 * c * (1.0 - c) * r["R_floe_impact_N"]
        return {
            "R_ice_N": r_ice * (1.0 + eps_lindqvist),
            "R_crush_N": r["R_level_N"] * (1.0 + eps_lindqvist),
            "R_break_N": 0.0,
            "R_sub_N": r["R_floe_impact_N"] * (1.0 + eps_lindqvist),
            "state": "brash",
            "D": d_eff,
        }

    # -- stage 2: open-water resistance -------------------------------------
    def R_openwater(self, V: float, *, eps_openwater: float = 0.0) -> float:
        """Holtrop-Mennen (1984) calm-water total resistance at ``V`` [N]."""
        from ..physics_kernels_holtrop1984 import (  # noqa: PLC0415
            HullGeometry,
            estimate_cm,
            estimate_cwp,
            holtrop1984_resistance,
        )

        cm = estimate_cm(self.config.Cb)
        cwp = estimate_cwp(self.config.Cb)
        geom = HullGeometry(
            name="ice_accuracy_budget_ref",
            l=self.config.L_pp,
            b=self.config.B,
            t=self.config.T,
            cb=self.config.Cb,
            cm=float(cm),
            cwp=float(cwp),
        )
        res = holtrop1984_resistance(geom, V)
        return res.rt * (1.0 + eps_openwater)

    # -- stage 3: total resistance ------------------------------------------
    def R_total(
        self,
        V: float,
        *,
        h: Optional[float] = None,
        sigma_b_MPa: Optional[float] = None,
        mu: Optional[float] = None,
        c: Optional[float] = None,
        eps_lindqvist: float = 0.0,
        eps_conc: float = 0.0,
        eps_openwater: float = 0.0,
    ) -> Dict[str, float]:
        """Total resistance ``R_openwater + R_ice`` at ``V`` [N]."""
        r_ice = self.R_ice(
            V, h=h, sigma_b_MPa=sigma_b_MPa, mu=mu, c=c,
            eps_lindqvist=eps_lindqvist, eps_conc=eps_conc,
        )
        r_ow = self.R_openwater(V, eps_openwater=eps_openwater)
        return {
            "R_total_N": r_ice["R_ice_N"] + r_ow,
            "R_ice_N": r_ice["R_ice_N"],
            "R_openwater_N": r_ow,
            "ice_share": r_ice["R_ice_N"] / (r_ice["R_ice_N"] + r_ow),
            **{k: v for k, v in r_ice.items() if k in ("R_crush_N", "R_break_N", "R_sub_N", "state", "D")},
        }

    # -- stage 4: required power --------------------------------------------
    def power_required_W(
        self,
        V: float,
        *,
        h: Optional[float] = None,
        sigma_b_MPa: Optional[float] = None,
        mu: Optional[float] = None,
        c: Optional[float] = None,
        eps_lindqvist: float = 0.0,
        eps_conc: float = 0.0,
        eps_openwater: float = 0.0,
        eps_prop: float = 0.0,
        eta_D: Optional[float] = None,
    ) -> float:
        """Shaft power ``P = R_total(V) V / eta_D`` [W]."""
        eta = self.config.eta_D if eta_D is None else eta_D
        eta_eff = eta * (1.0 + eps_prop)
        r = self.R_total(
            V, h=h, sigma_b_MPa=sigma_b_MPa, mu=mu, c=c,
            eps_lindqvist=eps_lindqvist, eps_conc=eps_conc,
            eps_openwater=eps_openwater,
        )
        return r["R_total_N"] * V / eta_eff

    # -- stage 5: achievable speed ------------------------------------------
    def V_ice(
        self,
        *,
        h: Optional[float] = None,
        sigma_b_MPa: Optional[float] = None,
        mu: Optional[float] = None,
        c: Optional[float] = None,
        eps_lindqvist: float = 0.0,
        eps_conc: float = 0.0,
        eps_openwater: float = 0.0,
        eps_prop: float = 0.0,
        eta_D: Optional[float] = None,
        v_lo: float = 0.01,
        tol: float = 1e-10,
        max_iter: int = 300,
    ) -> Dict[str, float]:
        """Achievable speed: root of ``P_req(V) = P_installed`` (bisection).

        ``P_req(V)`` is strictly increasing on the validity domain (both
        ``R_ice`` and ``R_openwater`` are non-decreasing in ``V`` and the
        ``V`` factor is positive), so the bracket is safe.
        """
        from ..ice.resistance import DomainLimits  # noqa: PLC0415

        v_hi = DomainLimits().v_limit(self._ship)
        target = self.config.P_installed_MW * 1e6

        def p_at(v: float) -> float:
            return self.power_required_W(
                v, h=h, sigma_b_MPa=sigma_b_MPa, mu=mu, c=c,
                eps_lindqvist=eps_lindqvist, eps_conc=eps_conc,
                eps_openwater=eps_openwater, eps_prop=eps_prop, eta_D=eta_D,
            )

        p_lo, p_hi = p_at(v_lo), p_at(v_hi)
        if target <= p_lo:
            v_star = 0.0
            residual = p_lo - target
        elif target >= p_hi:
            v_star = v_hi
            residual = p_hi - target
        else:
            lo, hi = v_lo, v_hi
            for _ in range(max_iter):
                mid = 0.5 * (lo + hi)
                if p_at(mid) < target:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < tol:
                    break
            v_star = 0.5 * (lo + hi)
            residual = p_at(v_star) - target
        return {
            "V_ice_ms": v_star,
            "V_ice_kn": v_star / KN_TO_MS,
            "P_req_MW": p_at(v_star) / 1e6,
            "P_installed_MW": self.config.P_installed_MW,
            "power_residual_W": residual,
            "capped": target >= p_hi,
        }

    # -- stage 6: CII -------------------------------------------------------
    def CII(
        self,
        *,
        h: Optional[float] = None,
        sigma_b_MPa: Optional[float] = None,
        mu: Optional[float] = None,
        c: Optional[float] = None,
        eps_lindqvist: float = 0.0,
        eps_conc: float = 0.0,
        eps_openwater: float = 0.0,
        eps_prop: float = 0.0,
        eta_D: Optional[float] = None,
    ) -> Dict[str, float]:
        """Carbon Intensity Indicator at the achievable speed.

        ``CII = P_req(V_ice) * SFC * CF / (DWT * V_ice_kn)`` [g CO2/(t nm)].
        """
        v = self.V_ice(
            h=h, sigma_b_MPa=sigma_b_MPa, mu=mu, c=c,
            eps_lindqvist=eps_lindqvist, eps_conc=eps_conc,
            eps_openwater=eps_openwater, eps_prop=eps_prop, eta_D=eta_D,
        )
        p_kw = v["P_req_MW"] * 1e3
        cii = p_kw * self.config.SFC_g_kWh * self.config.CF_CO2 / (
            self.config.DWT_t * v["V_ice_kn"]
        )
        return {
            "CII_g_tnm": cii,
            "V_ice_ms": v["V_ice_ms"],
            "V_ice_kn": v["V_ice_kn"],
            "P_req_MW": v["P_req_MW"],
        }

    # -- CII rating band (IMO reference-line classification) ----------------
    def cii_rating(
        self,
        cii_g_tnm: float,
        *,
        ship_type: str = "bulk_carrier",
    ) -> str:
        """Map an attained CII to the IMO A-E rating band.

        The band is defined by the distance of the attained CII from the
        reference line ``CII_ref = a * DWT^(-c)`` (MEPC.339(76) default
        coefficients for the ship type).  Bands: ``A`` (<= 0.90 ref),
        ``B`` (<= 0.98), ``C`` (<= 1.06), ``D`` (<= 1.14), ``E`` (> 1.14).
        """
        from ..physics_kernels_holtrop1984 import EEDI_REFERENCE  # noqa: PLC0415

        if ship_type not in EEDI_REFERENCE:
            ship_type = "bulk carrier"
        a, c = EEDI_REFERENCE[ship_type]
        ref = a * self.config.DWT_t ** (-c)
        ratio = cii_g_tnm / ref
        if ratio <= 0.90:
            return "A"
        if ratio <= 0.98:
            return "B"
        if ratio <= 1.06:
            return "C"
        if ratio <= 1.14:
            return "D"
        return "E"


def chain_result(
    chain: IceChain,
    inputs: Dict[str, float],
) -> Dict[str, Any]:
    """Evaluate the full chain for one input vector (stage-resolved).

    ``inputs`` uses the chain's own vocabulary (see the module docstring);
    missing keys fall back to the ``ChainConfig`` nominal values.
    """
    h = inputs.get("h", chain.config.h_ice_m)
    sigma_b = inputs.get("sigma_b_MPa", chain.config.sigma_b_MPa)
    mu = inputs.get("mu", chain.config.mu_hull)
    c = inputs.get("c", chain.config.c_conc)
    eps_l = inputs.get("eps_lindqvist", 0.0)
    eps_conc = inputs.get("eps_conc", 0.0)
    eps_ow = inputs.get("eps_openwater", 0.0)
    eps_p = inputs.get("eps_prop", 0.0)
    eta = inputs.get("eta_D", None)

    r_ice = chain.R_ice(
        3.0, h=h, sigma_b_MPa=sigma_b, mu=mu, c=c,
        eps_lindqvist=eps_l, eps_conc=eps_conc,
    )
    v = chain.V_ice(
        h=h, sigma_b_MPa=sigma_b, mu=mu, c=c,
        eps_lindqvist=eps_l, eps_conc=eps_conc,
        eps_openwater=eps_ow, eps_prop=eps_p, eta_D=eta,
    )
    # CII is derived from the already-computed V_ice (no second bisection):
    #   CII = P_req(V_ice) * SFC * CF / (DWT * V_ice_kn)
    p_kw = v["P_req_MW"] * 1e3
    cii = p_kw * chain.config.SFC_g_kWh * chain.config.CF_CO2 / (
        chain.config.DWT_t * v["V_ice_kn"]
    )
    return {
        "R_ice_N": r_ice["R_ice_N"],
        "R_ice_kN": r_ice["R_ice_N"] / 1e3,
        "R_ice_state": r_ice["state"],
        "D": r_ice["D"],
        "V_ice_ms": v["V_ice_ms"],
        "V_ice_kn": v["V_ice_kn"],
        "P_req_MW": v["P_req_MW"],
        "CII_g_tnm": cii,
        "rating": chain.cii_rating(cii),
    }
