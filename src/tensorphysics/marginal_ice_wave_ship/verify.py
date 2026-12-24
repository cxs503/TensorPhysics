"""Independent verification of the attenuation model (C1 cross-check).

The production path uses the Squire (2007) energy-method closed form
(alpha = (eta/2) k f_ice).  This module re-derives the attenuation from a
*different* route: solve the damped complex dispersion relation

    D (1 + i eta) k^4 - rho_w g k^2 - rho_w omega^2 = 0

for the complex wavenumber k = k_r + i k_i and take alpha = k_i = Im(k).
Agreement between the two routes (expected to O(eta^2), i.e. well inside the
20% C1 gate) guards against implementation error in either path.
"""

from __future__ import annotations

import numpy as np

from .attenuation import flexural_rigidity, wavenumber
from .constants import G, RHO_W


def complex_root_attenuation(omega: float, h: float, E: float, nu: float,
                            eta: float, rho_w: float = RHO_W,
                            g: float = G) -> dict:
    """Attenuation from the complex-root of the damped dispersion relation.

    Returns dict with k_r, k_i (= alpha), and the real-root wavenumber for
    comparison.
    """
    D = flexural_rigidity(h, E, nu)
    if D <= 0:
        return {"k_r": wavenumber(omega, 0.0, rho_w, g), "k_i": 0.0,
                "alpha": 0.0}
    # Solve in u = k^2:  D(1+i eta) u^2 - rho_w g u - rho_w omega^2 = 0
    A = D * (1.0 + 1j * eta)
    B = -rho_w * g
    C = -rho_w * omega**2
    disc = B * B - 4.0 * A * C
    u1 = (-B + np.sqrt(disc)) / (2.0 * A)
    u2 = (-B - np.sqrt(disc)) / (2.0 * A)
    # physical root: positive real part, small positive imaginary part
    for u in (u1, u2):
        if u.real > 0 and u.imag >= -1e-12:
            k = np.sqrt(u)
            if k.real > 0:
                return {"k_r": float(k.real), "k_i": float(k.imag),
                        "alpha": float(k.imag)}
    raise RuntimeError("no physical complex root found")
