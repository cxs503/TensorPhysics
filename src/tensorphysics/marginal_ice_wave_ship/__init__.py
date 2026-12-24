"""Marginal-ice wave-ice-ship three-body coupling (P9102W3-N10, inherits IN157-N04).

Scope
-----
A reduced-order, physically-anchored model of a ship navigating a *marginal*
(broken-floe) sea-ice field in regular waves. Four coupled pieces:

(a) Wave attenuation in the ice field:  E(x) = E_0 * exp(-2 * alpha * x),
    with alpha = alpha_scatter + alpha_absorb.  The absorption term follows the
    Squire (2007) flexural-attenuation result for a thin elastic ice plate; the
    scattering term models energy lost to floe-edge scattering in a broken field.
(b) Ice bending-failure criterion:  sigma_b = rho_w * g * a * (k * h_ice)^2,
    ice breaks when sigma_b > sigma_flex (experimental flexural strength).
(c) Ship motion response (RAO) in the wave-ice coupled field: the open-water
    heave RAO corrected for (i) local wave attenuation at the ship and (ii) the
    extra damping the ice field adds.
(d) Parameter sweep over h_ice in [0.1, 1.0] m, H in [0.5, 3.0] m, T in [4, 12] s.

Design discipline (inherited from the parent-node failure): the acceptance
criteria are pre-declared *before* implementation and every reported number is
machine-generated (zero hand-copying).  See ``verify.py`` for the independent
cross-checks and ``sweep.py`` for the parameter study.

This module is self-contained (numpy/scipy only) and carries no domain
semantics beyond the ice/wave/ship physics it models.
"""

from .constants import (
    G,
    RHO_W,
    E_ICE,
    NU_ICE,
    ETA_LOSS,
    SIGMA_FLEX,
    L_FLOE,
    C_SCATTER,
    IceProperties,
    default_ice,
)
from .attenuation import (
    flexural_rigidity,
    wavenumber,
    ice_energy_fraction,
    alpha_absorb,
    alpha_scatter,
    attenuation_coeff,
    wave_energy,
    wave_amplitude,
)
from .ice_failure import (
    bending_stress,
    ice_breaks,
    critical_amplitude,
)
from .rao import (
    rao_open,
    rao_ice,
    ship_motion,
)
from .sweep import run_sweep, default_grids
from .verify import complex_root_attenuation

__all__ = [
    "G", "RHO_W", "E_ICE", "NU_ICE", "ETA_LOSS", "SIGMA_FLEX", "L_FLOE",
    "C_SCATTER", "IceProperties", "default_ice",
    "flexural_rigidity", "wavenumber", "ice_energy_fraction",
    "alpha_absorb", "alpha_scatter", "attenuation_coeff",
    "wave_energy", "wave_amplitude",
    "bending_stress", "ice_breaks", "critical_amplitude",
    "rao_open", "rao_ice", "ship_motion",
    "run_sweep", "default_grids",
    "complex_root_attenuation",
]
