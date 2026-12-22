"""(d) Parameter sweep over h_ice, H, T.

Grid (node contract): h_ice in [0.1, 1.0] m, H in [0.5, 3.0] m, T in [4, 12] s.
Each combination is a light algebraic evaluation (no PDE solve), so the full
grid runs in seconds locally; heavy variants would be dispatched to the
cluster queue per platform discipline.
"""

from __future__ import annotations

import numpy as np

from .attenuation import attenuation_coeff
from .constants import (C_SCATTER, E_ICE, ETA_LOSS, G, L_FLOE, NU_ICE,
                        RHO_W, SIGMA_FLEX)
from .ice_failure import bending_stress, critical_amplitude, ice_breaks
from .rao import ship_motion

# Representative medium ship (heave oscillator parameters, model inputs).
OMEGA_N = 0.6        # rad/s  (heave natural period ~ 10.5 s)
ZETA_OPEN = 0.05     # -
ZETA_ICE = 0.10      # -  (additional ice-field damping)
X_SHIP = 1000.0      # m  (ship position into the ice field)


def default_grids(n_h: int = 5, n_H: int = 5, n_T: int = 5):
    """Default sweep grids covering the node-contract ranges."""
    h = np.linspace(0.1, 1.0, n_h)
    H = np.linspace(0.5, 3.0, n_H)
    T = np.linspace(4.0, 12.0, n_T)
    return h, H, T


def run_sweep(h_grid, H_grid, T_grid,
              E: float = E_ICE, nu: float = NU_ICE, eta: float = ETA_LOSS,
              sigma_flex: float = SIGMA_FLEX, L_floe: float = L_FLOE,
              C_s: float = C_SCATTER, rho_w: float = RHO_W, g: float = G,
              omega_n: float = OMEGA_N, zeta_open: float = ZETA_OPEN,
              zeta_ice: float = ZETA_ICE, x_ship: float = X_SHIP) -> list:
    """Evaluate the full wave-ice-ship chain on the (h, H, T) grid.

    Returns a list of result dicts (one per grid point), each carrying the
    attenuation, failure and RAO quantities plus the input parameters.
    """
    out = []
    for h in h_grid:
        for H in H_grid:
            for T in T_grid:
                omega = 2.0 * np.pi / T
                a_0 = 0.5 * H
                att = attenuation_coeff(omega, h, E, nu, eta, L_floe, C_s,
                                        rho_w, g)
                k = att["k"]
                sigma_b = bending_stress(a_0, k, h, rho_w, g)
                breaks = ice_breaks(a_0, k, h, sigma_flex, rho_w, g)
                a_crit = critical_amplitude(k, h, sigma_flex, rho_w, g)
                motion = ship_motion(a_0, omega, omega_n, zeta_open, zeta_ice,
                                     att["alpha"], x_ship)
                out.append({
                    "h_ice": float(h),
                    "H": float(H),
                    "T": float(T),
                    "omega": float(omega),
                    "a_0": float(a_0),
                    "k": k,
                    "wavelength": att["wavelength"],
                    "f_ice": att["f_ice"],
                    "alpha_absorb": att["alpha_absorb"],
                    "alpha_scatter": att["alpha_scatter"],
                    "alpha": att["alpha"],
                    "sigma_b": float(sigma_b),
                    "sigma_flex": float(sigma_flex),
                    "ice_breaks": bool(breaks),
                    "a_crit": a_crit,
                    "a_ship": motion["a_ship"],
                    "rao_open": motion["rao_open"],
                    "rao_ice": motion["rao_ice"],
                    "X": motion["X"],
                })
    return out
