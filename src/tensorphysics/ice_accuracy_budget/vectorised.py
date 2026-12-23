"""Vectorised ice-navigation chain (fast Monte-Carlo path).

The scalar :class:`~tensorphysics.ice_accuracy_budget.chain.IceChain`
evaluates one input vector at a time (used by the delta method and the
attribution cross-check).  For the ``N = 1e6`` Monte-Carlo arm this is too
slow -- every sample needs a bisection on the power balance.

This module provides the *same* physics in a vectorised form: a batch of
``(h, sigma_b, mu, c, eps_*)`` samples is evaluated through the chain with
numpy array operations, and the achievable speed is found by a *vectorised
bisection* (all samples share the same iteration schedule, so the cost is
``O(log(bracket))`` vectorised ``R_total`` calls instead of ``O(N)`` scalar
ones).

The vectorised chain reproduces the *full* Holtrop-1984 and Lindqvist-1989
physics of the scalar chain (verified by ``test_vectorised_matches_scalar``),
so the two routes can be cross-checked without changing the physics.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .chain import ChainConfig, KN_TO_MS, K_CB

#: vectorised bisection schedule (bracket [0.01, v_hi] ~ 9.6 m/s wide;
#: 60 halvings -> 8.7e-12 m/s resolution, far below the 1e-8 target)
N_BISECT = 60

G = 9.80665
RHO_SEA = 1025.0
NU_SEA = 1.19e-6


def _lindqvist_batch(
    h: np.ndarray,
    V: np.ndarray,
    sigma_c: np.ndarray,
    sigma_f: np.ndarray,
    mu: np.ndarray,
    B: float,
    phi_rad: float,
    alpha_rad: float,
    k_bend: float,
    rho_i: float,
    g: float,
) -> Dict[str, np.ndarray]:
    """Lindqvist (1989) three components, vectorised (same as scalar chain).

    ``R_crush = 0.5 sigma_c h^2 (tan(alpha) + mu/cos(alpha))``
    ``R_break = 0.5 sigma_f h B (sin(phi/2) + mu cos(phi/2)) / k_bend``
    ``R_sub   = (0.15 + 0.3 Fr_h) rho_i V^2 h B``, ``Fr_h = V/sqrt(g h)``
    """
    tan_a = math.tan(alpha_rad)
    cos_a = math.cos(alpha_rad)
    r_crush = 0.5 * sigma_c * h * h * (tan_a + mu / cos_a)
    r_break = (
        0.5 * sigma_f * h * B
        * (math.sin(phi_rad / 2.0) + mu * math.cos(phi_rad / 2.0))
        / k_bend
    )
    fr_h = V / np.sqrt(g * h)
    c_s = 0.15 + 0.3 * fr_h
    r_sub = c_s * rho_i * V * V * h * B
    return {
        "R_crush_N": r_crush,
        "R_break_N": r_break,
        "R_sub_N": r_sub,
        "R_total_N": r_crush + r_break + r_sub,
    }


def _holtrop_coeffs(cfg: ChainConfig) -> Dict[str, float]:
    """Precompute the hull-geometry coefficients of Holtrop-1984 (V-independent)."""
    from ..physics_kernels_holtrop1984 import (  # noqa: PLC0415
        c7_coefficient,
        c15_coefficient,
        correlation_allowance,
        estimate_cm,
        estimate_cwp,
        iE_coefficient,
        wetted_surface,
    )

    l, b, t, cb = cfg.L_pp, cfg.B, cfg.T, cfg.Cb
    cm = float(estimate_cm(cb))
    cwp = float(estimate_cwp(cb))
    vol = cb * l * b * t
    cp = cb / cm
    s = wetted_surface(l, b, t, cb, cm, cwp, 0.0)
    c7 = c7_coefficient(b, l)
    ie = iE_coefficient(l, b, cwp, cp, 0.0, vol, l)
    if cp < 0.8:
        c16 = 8.07981 * cp - 13.8673 * cp ** 2 + 6.984388 * cp ** 3
    else:
        c16 = 1.73014 - 0.7067 * cp
    m1 = 0.0140407 * l / t - 1.75254 * vol ** (1.0 / 3.0) / l - 4.79323 * b / l - c16
    lam = 1.446 * cp - 0.03 * l / b if l / b < 12.0 else 1.446 * cp - 0.36
    l3v = l ** 3 / vol
    c15 = c15_coefficient(l3v, vol)
    ca = correlation_allowance(l)
    return {
        "l": l, "b": b, "t": t, "cb": cb, "cm": cm, "cwp": cwp,
        "vol": vol, "cp": cp, "s": s, "c7": c7, "ie": ie, "c16": c16,
        "m1": m1, "lam": lam, "c15": c15, "ca": ca,
    }


def _holtrop_batch(
    V: np.ndarray,
    cfg: ChainConfig,
    eps_openwater: np.ndarray,
    coeffs: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Holtrop-1984 total resistance, vectorised (full physics, abt=at=0)."""
    c = coeffs or _holtrop_coeffs(cfg)
    l, b, t = c["l"], c["b"], c["t"]
    s, vol = c["s"], c["vol"]
    fn = V / math.sqrt(G * l)
    re = V * l / NU_SEA
    # ITTC-57 friction line, vectorised (np.log10)
    cf = 0.075 / (np.log10(re) - 2.0) ** 2
    rf = 0.5 * RHO_SEA * V * V * s * cf
    # form factor (1+k): exact Holtrop-1984 (c14 = 1 for cstern = 0)
    l3v = l ** 3 / vol
    one_plus_k = (
        0.93
        + 0.487118 * (b / l) ** 1.06806 * (t / l) ** 0.46106
        * (l / vol ** (1.0 / 3.0)) ** 0.121563 * l3v ** 0.36486
        * (1.0 - c["cp"]) ** (-0.604247)
    )
    # wave resistance (abt=0 -> c2=1, c5=1)
    c1 = 2223105.0 * c["c7"] ** 3.78613 * (t / b) ** 1.07961 * (90.0 - c["ie"]) ** (-1.37565)
    m4 = c["c15"] * 0.4 * np.exp(-0.034 * fn ** -3.29)
    rw = (
        c1 * vol * RHO_SEA * G
        * np.exp(c["m1"] * fn ** -0.9 + m4 * np.cos(c["lam"] * fn ** -2))
    )
    # correlation allowance
    ra = 0.5 * RHO_SEA * V * V * s * c["ca"]
    rt = one_plus_k * rf + rw + ra
    return rt * (1.0 + eps_openwater)


def vectorised_v_ice(
    cfg: ChainConfig,
    h: np.ndarray,
    sigma_b_MPa: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    eps_lindqvist: np.ndarray,
    eps_conc: np.ndarray,
    eps_openwater: np.ndarray,
    eps_prop: np.ndarray,
    *,
    v_lo: float = 0.01,
    n_bisect: int = N_BISECT,
) -> Dict[str, np.ndarray]:
    """Vectorised achievable speed (power-balance bisection on a batch).

    Returns the ``V_ice`` [m/s], the required power [MW] and the stage
    breakdown for the batch.
    """
    g = G
    rho_i = 900.0
    k_bend = 2.0
    phi_rad = math.radians(cfg.bow_angle_deg)
    alpha_rad = math.radians(cfg.flare_rad if hasattr(cfg, "flare_rad") else cfg.flare_deg)
    alpha_rad = math.radians(cfg.flare_deg)

    v_hi = 0.25 * math.sqrt(g * cfg.L_pp)
    target = cfg.P_installed_MW * 1e6
    eta_eff = cfg.eta_D * (1.0 + eps_prop)

    sigma_c = K_CB * sigma_b_MPa * 1e6
    sigma_f = sigma_b_MPa * 1e6
    coeffs = _holtrop_coeffs(cfg)

    # vectorised bisection on the power balance
    lo = np.full_like(h, v_lo, dtype=float)
    hi = np.full_like(h, v_hi, dtype=float)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        r_ice = _lindqvist_batch(
            h, mid, sigma_c, sigma_f, mu, cfg.B, phi_rad, alpha_rad,
            k_bend, rho_i, g,
        )
        # brash concentration: D(c) * R_level + 4c(1-c) R_impact
        c_crit = 0.6
        d = np.where(c <= c_crit, c, c + (1.0 - c) * ((c - c_crit) / (1.0 - c_crit)) ** 2)
        d = d * (1.0 + eps_conc)
        r_impact = 0.5 * 0.5 * rho_i * h * mid * mid * cfg.B  # C_impact = 0.5
        r_ice_tot = d * r_ice["R_total_N"] + 4.0 * c * (1.0 - c) * r_impact
        r_ice_tot = r_ice_tot * (1.0 + eps_lindqvist)
        r_ow = _holtrop_batch(mid, cfg, eps_openwater, coeffs)
        r_tot = r_ice_tot + r_ow
        p_req = r_tot * mid / eta_eff
        lo = np.where(p_req < target, mid, lo)
        hi = np.where(p_req < target, hi, mid)

    v_star = 0.5 * (lo + hi)
    r_ice_f = _lindqvist_batch(
        h, v_star, sigma_c, sigma_f, mu, cfg.B, phi_rad, alpha_rad,
        k_bend, rho_i, g,
    )
    d_f = np.where(c <= c_crit, c, c + (1.0 - c) * ((c - c_crit) / (1.0 - c_crit)) ** 2)
    d_f = d_f * (1.0 + eps_conc)
    r_impact_f = 0.5 * 0.5 * rho_i * h * v_star * v_star * cfg.B  # C_impact = 0.5
    r_ice_f_tot = d_f * r_ice_f["R_total_N"] + 4.0 * c * (1.0 - c) * r_impact_f
    r_ice_f_tot = r_ice_f_tot * (1.0 + eps_lindqvist)
    r_ow_f = _holtrop_batch(v_star, cfg, eps_openwater, coeffs)
    r_tot_f = r_ice_f_tot + r_ow_f
    p_req_f = r_tot_f * v_star / eta_eff

    return {
        "V_ice_ms": v_star,
        "V_ice_kn": v_star / KN_TO_MS,
        "P_req_MW": p_req_f / 1e6,
        "R_ice_N": r_ice_f_tot,
        "R_openwater_N": r_ow_f,
        "R_total_N": r_tot_f,
        "ice_share": r_ice_f_tot / r_tot_f,
    }


def vectorised_cii(
    cfg: ChainConfig,
    v_ice_ms: np.ndarray,
    p_req_mw: np.ndarray,
) -> np.ndarray:
    """Vectorised CII ``[g CO2/(t nm)]`` at the achievable speed."""
    p_kw = p_req_mw * 1e3
    return p_kw * cfg.SFC_g_kWh * cfg.CF_CO2 / (cfg.DWT_t * v_ice_ms / KN_TO_MS)
