"""Independent small-loss complex dispersion root (absorption only).

For exp(i*(kx-omega*t)), passive rigidity D*(1-i*eta) gives Im(k)>=0.
Floe scattering is not represented by this homogeneous plate equation.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import root

from .attenuation import flexural_rigidity
from .constants import G, RHO_W


def complex_root_attenuation(omega: float, h: float, E: float, nu: float,
                            eta: float, rho_w: float = RHO_W,
                            g: float = G) -> dict:
    """Solve the dimensionless complex quintic independently of the real solver."""
    D = flexural_rigidity(h, E, nu)
    if not all(np.isfinite(x) for x in (omega, D, eta, rho_w, g)) or omega < 0 or D < 0 or eta < 0 or rho_w <= 0 or g <= 0:
        raise ValueError("invalid complex dispersion parameters")
    if D == 0 or omega == 0:
        return {"k_r": omega**2/g, "k_i": 0.0, "alpha": 0.0}
    scale = min(omega**2/g, (rho_w*omega**2/D)**0.2)
    a = g*scale/omega**2
    b = D*scale**5/(rho_w*omega**2)

    def residual(x):
        q = complex(*x)
        z = a*q + b*(1-1j*eta)*q**5 - 1
        return [z.real, z.imag]

    sol = root(residual, [0.8, 0.001], tol=1e-12)
    if np.linalg.norm(residual(sol.x)) >= 1e-11 or sol.x[0] <= 0 or sol.x[1] < 0:
        raise RuntimeError("no physical complex root found")
    k = complex(*sol.x)*scale
    return {"k_r": float(k.real), "k_i": float(k.imag), "alpha": float(k.imag)}
