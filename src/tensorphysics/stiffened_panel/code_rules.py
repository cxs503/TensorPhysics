"""Code rules for patch-loading resistance of a stiffened web panel.

Two independent reference formulas are implemented so that the nonlinear FEM
calibration surface can be compared against (i) the Eurocode 3 Part 1-5
section-6 plate-buckling resistance and (ii) the classical von Karman
effective-width ultimate strength.  Both are expressed as an *ultimate
compressive stress* ``sigma_u`` on the web plate; the corresponding ultimate
load on a sub-panel of breadth ``b`` and thickness ``t`` is
``Q_u = sigma_u * t * b`` (force per unit span length).

All functions are pure (no I/O) and take explicit SI inputs so that every
number in a report can be recomputed from the persisted geometry dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


# ---------------------------------------------------------------------------
# Elastic critical stress (Levy / Navier, simply supported, uniaxial)
# ---------------------------------------------------------------------------
def levy_buckling_factor(a: float, b: float, m_max: int = None) -> float:
    """Minimum Levy buckling factor ``k = min_m (m b/a + a/(m b))^2``.

    For a long plate (``a/b -> inf``) this tends to 4.  The search runs to
    ``m_max`` (default: the optimal mode ``m ~ a/b`` plus a margin).
    """
    r = a / b
    if m_max is None:
        m_max = max(40, int(r) + 10)
    best = np.inf
    for m in range(1, m_max + 1):
        k = (m / r + r / m) ** 2
        if k < best:
            best = k
    return float(best)


def levy_critical_stress(a: float, b: float, t: float, E: float,
                         nu: float) -> Dict[str, float]:
    """Analytic simply-supported uniaxial buckling stress.

    ``sigma_cr = k pi^2 D / (b^2 t)`` with ``D = E t^3 / (12 (1-nu^2))``.
    """
    D = E * t**3 / (12.0 * (1.0 - nu**2))
    k = levy_buckling_factor(a, b)
    sigma_cr = k * np.pi**2 * D / (b**2 * t)
    return {"sigma_cr": float(sigma_cr), "k": k, "D": float(D)}


# ---------------------------------------------------------------------------
# EN 1993-1-5 section 6 (plate buckling resistance)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EC3PatchResult:
    """EC3-1-5 section-6 patch-loading resistance of a web sub-panel."""

    sigma_cr_el: float      # elastic critical stress (Pa)
    alpha_c: float          # buckling factor (aspect dependent)
    lambda_bar: float       # relative slenderness
    chi: float              # reduction factor
    sigma_u: float          # ultimate (design) compressive stress (Pa)
    regime: str             # "stocky" / "intermediate" / "slender"


def ec3_1_5_patch_resistance(a: float, b: float, t: float, E: float,
                             nu: float, sigma_y: float) -> EC3PatchResult:
    """EN 1993-1-5 section 6.2 uniaxial-compression plate resistance.

    * ``alpha_c = 2.35 + 1.4/(a/b)^2``  (simply supported, ``a/b >= 1``)
    * ``sigma_cr_el = alpha_c * pi^2 E / (12 (1-nu^2)) * (t/b)^2``
    * ``lambda_bar = sqrt(sigma_y / sigma_cr_el)``
    * reduction factor (plate curve a):
      ``chi = 1`` for ``lambda_bar <= 0.2``;
      ``chi = 0.97 + 0.21/lambda_bar - 0.14/lambda_bar^2`` for
      ``0.2 < lambda_bar <= 1.0``;
      ``chi = 1/lambda_bar^2`` for ``lambda_bar > 1.0``.
    * ``sigma_u = chi * sigma_y``.
    """
    if a < b:
        # The formula is stated for a/b >= 1; swap so that b is the shorter
        # (loaded-width) dimension.
        a, b = b, a
    alpha_c = 2.35 + 1.4 / (a / b) ** 2
    sigma_cr_el = alpha_c * np.pi**2 * E / (12.0 * (1.0 - nu**2)) * (t / b) ** 2
    lambda_bar = float(np.sqrt(sigma_y / sigma_cr_el))
    if lambda_bar <= 0.2:
        chi, regime = 1.0, "stocky"
    elif lambda_bar <= 1.0:
        chi, regime = 0.97 + 0.21 / lambda_bar - 0.14 / lambda_bar**2, "intermediate"
    else:
        chi, regime = 1.0 / lambda_bar**2, "slender"
    return EC3PatchResult(
        sigma_cr_el=float(sigma_cr_el), alpha_c=float(alpha_c),
        lambda_bar=lambda_bar, chi=float(chi),
        sigma_u=float(chi * sigma_y), regime=regime)


# ---------------------------------------------------------------------------
# von Karman effective width
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VonKarmanResult:
    """von Karman effective-width ultimate strength of a web sub-panel."""

    sigma_cr: float         # elastic critical stress (Levy, Pa)
    sigma_u: float          # ultimate compressive stress (Pa)
    b_eff: float            # effective width (m)
    b: float                # actual width (m)


def von_karman_effective_width(a: float, b: float, t: float, E: float,
                              nu: float, sigma_y: float) -> VonKarmanResult:
    """Classical von Karman parabolic ultimate strength.

    * ``sigma_cr`` from the Levy solution (simply supported).
    * ``sigma_u = min(sigma_y, (sigma_cr + sigma_y)/2)``.
    * ``b_eff = b * sqrt(min(1, sigma_cr/sigma_y))``.
    """
    lev = levy_critical_stress(a, b, t, E, nu)
    sigma_cr = lev["sigma_cr"]
    sigma_u = min(sigma_y, 0.5 * (sigma_cr + sigma_y))
    b_eff = b * float(np.sqrt(min(1.0, sigma_cr / sigma_y)))
    return VonKarmanResult(sigma_cr=float(sigma_cr), sigma_u=float(sigma_u),
                           b_eff=float(b_eff), b=float(b))


# ---------------------------------------------------------------------------
# Stiffener flange local buckling (outstand plate, simply supported)
# ---------------------------------------------------------------------------
def flange_local_buckling(d: float, t: float, E: float, nu: float,
                          sigma_y: float) -> Dict[str, float]:
    """Local buckling of a stiffener flange outstand (simply supported strip).

    ``sigma_cr = k pi^2 D / (d^2 t)`` with ``k = 0.42`` (simply supported
    outstand, uniaxial compression) and the von Karman ultimate
    ``sigma_u = min(sigma_y, (sigma_cr + sigma_y)/2)``.
    """
    D = E * t**3 / (12.0 * (1.0 - nu**2))
    k = 0.42
    sigma_cr = k * np.pi**2 * D / (d**2 * t)
    sigma_u = min(sigma_y, 0.5 * (sigma_cr + sigma_y))
    return {"sigma_cr": float(sigma_cr), "sigma_u": float(sigma_u),
            "d": float(d), "t": float(t), "d_over_t": float(d / t)}
