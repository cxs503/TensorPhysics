"""(a) Wave attenuation in a marginal-ice field.

Model
-----
Deep-water flexural-gravity waves under a thin elastic ice plate.

Dispersion relation (deep water, no surface tension):

    D k^4 - rho_w g k^2 - rho_w omega^2 = 0,      D = E h^3 / (12 (1-nu^2))

The (real) wavenumber k is the positive root.  The fraction of wave energy
stored in the ice plate is

    f_ice = D k^4 / (D k^4 + rho_w g k^2)          (-> 0 as h -> 0, -> 1 as h -> inf)

Absorption (flexural damping, Squire 2007 energy method):

    alpha_absorb = (eta / 2) * k * f_ice

Scattering (floe-edge scattering in a broken field, Rayleigh-to-geometric
interpolation on the dimensionless floe size k*L_floe):

    alpha_scatter = C_s * k * f_ice * (k L_floe)^2 / (1 + (k L_floe)^2)

Total attenuation coefficient:

    alpha = alpha_scatter + alpha_absorb

and the wave energy decays as  E(x) = E_0 exp(-2 alpha x)  (amplitude as
exp(-alpha x)).  Both terms carry the f_ice factor, so alpha -> 0 as
h_ice -> 0 (negative control C3).
"""

from __future__ import annotations

import numpy as np

from .constants import G, RHO_W


def flexural_rigidity(h: float, E: float, nu: float) -> float:
    """Thin-plate flexural rigidity D = E h^3 / (12 (1 - nu^2))  [N m]."""
    if h < 0:
        raise ValueError("ice thickness must be >= 0")
    return E * h**3 / (12.0 * (1.0 - nu**2))


def wavenumber(omega: float, D: float, rho_w: float = RHO_W, g: float = G) -> float:
    """Positive real root of D k^4 - rho_w g k^2 - rho_w omega^2 = 0.

    Solved in u = k^2:  D u^2 - rho_w g u - rho_w omega^2 = 0.
    """
    if omega < 0:
        raise ValueError("omega must be >= 0")
    if D <= 0:
        # open water: omega^2 = g k^2
        return omega**2 / g if omega > 0 else 0.0
    a = D
    b = -rho_w * g
    c = -rho_w * omega**2
    disc = b * b - 4.0 * a * c
    u = (-b + np.sqrt(disc)) / (2.0 * a)
    return float(np.sqrt(max(u, 0.0)))


def ice_energy_fraction(k: float, D: float, rho_w: float = RHO_W, g: float = G) -> float:
    """f_ice = D k^4 / (D k^4 + rho_w g k^2) in [0, 1]."""
    if k <= 0 or D <= 0:
        return 0.0
    dk4 = D * k**4
    wgk2 = rho_w * g * k**2
    return float(dk4 / (dk4 + wgk2))


def alpha_absorb(k: float, D: float, eta: float, rho_w: float = RHO_W, g: float = G) -> float:
    """Squire (2007) flexural absorption: (eta/2) k f_ice  [1/m]."""
    return 0.5 * eta * k * ice_energy_fraction(k, D, rho_w, g)


def alpha_scatter(k: float, D: float, L_floe: float, C_s: float,
                  rho_w: float = RHO_W, g: float = G) -> float:
    """Floe-edge scattering attenuation [1/m].

    C_s * k * f_ice * (k L_floe)^2 / (1 + (k L_floe)^2).
    -> 0 as h -> 0 (via f_ice) and as k L_floe -> 0 (long waves).
    """
    if k <= 0 or D <= 0 or L_floe <= 0:
        return 0.0
    f_ice = ice_energy_fraction(k, D, rho_w, g)
    x = k * L_floe
    return float(C_s * k * f_ice * x**2 / (1.0 + x**2))


def attenuation_coeff(omega: float, h: float, E: float, nu: float, eta: float,
                      L_floe: float, C_s: float,
                      rho_w: float = RHO_W, g: float = G) -> dict:
    """Full attenuation coefficient alpha = alpha_scatter + alpha_absorb.

    Returns a dict with alpha and its components (all [1/m]).
    """
    D = flexural_rigidity(h, E, nu)
    k = wavenumber(omega, D, rho_w, g)
    a_abs = alpha_absorb(k, D, eta, rho_w, g)
    a_scat = alpha_scatter(k, D, L_floe, C_s, rho_w, g)
    return {
        "omega": float(omega),
        "h_ice": float(h),
        "D": float(D),
        "k": float(k),
        "wavelength": float(2.0 * np.pi / k) if k > 0 else float("inf"),
        "f_ice": float(ice_energy_fraction(k, D, rho_w, g)),
        "alpha_absorb": float(a_abs),
        "alpha_scatter": float(a_scat),
        "alpha": float(a_abs + a_scat),
    }


def wave_energy(x: float, E_0: float, alpha: float) -> float:
    """E(x) = E_0 exp(-2 alpha x)  [J/m^2]."""
    return float(E_0 * np.exp(-2.0 * alpha * x))


def wave_amplitude(x: float, a_0: float, alpha: float) -> float:
    """a(x) = a_0 exp(-alpha x)  [m]."""
    return float(a_0 * np.exp(-alpha * x))
