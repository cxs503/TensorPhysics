"""(b) Ice bending-failure criterion.

Criterion (inherited from parent node IN157-N04):

    sigma_b = rho_w * g * a * (k * h_ice)^2

where a is the local wave amplitude [m], k the wavenumber [1/m] and h_ice the
ice thickness [m].  The ice plate breaks when  sigma_b > sigma_flex, with
sigma_flex the experimental flexural strength of first-year ice (0.1-0.5 MPa;
central design value 0.3 MPa, Jones 1971 / Coon et al. 1974 / Assadi & Jones
1981).

The criterion is a simplified scaling (wave pressure rho_w g a times the
dimensionless curvature factor (k h)^2).  It is implemented exactly as
specified by the node contract; its range of validity and limitations are
discussed in the report.
"""

from __future__ import annotations

from .constants import G, RHO_W, SIGMA_FLEX


def bending_stress(a: float, k: float, h: float,
                   rho_w: float = RHO_W, g: float = G) -> float:
    """sigma_b = rho_w g a (k h)^2  [Pa]."""
    if a < 0 or k < 0 or h < 0:
        raise ValueError("amplitude, wavenumber and thickness must be >= 0")
    return float(rho_w * g * a * (k * h) ** 2)


def ice_breaks(a: float, k: float, h: float, sigma_flex: float = SIGMA_FLEX,
               rho_w: float = RHO_W, g: float = G) -> bool:
    """True when sigma_b > sigma_flex."""
    return bending_stress(a, k, h, rho_w, g) > sigma_flex


def critical_amplitude(k: float, h: float, sigma_flex: float = SIGMA_FLEX,
                       rho_w: float = RHO_W, g: float = G) -> float:
    """Wave amplitude a_crit at which sigma_b = sigma_flex  [m].

    a_crit = sigma_flex / (rho_w g (k h)^2).  Infinite when k h -> 0
    (no bending failure possible for that combination).
    """
    if k <= 0 or h <= 0:
        return float("inf")
    return float(sigma_flex / (rho_w * g * (k * h) ** 2))
