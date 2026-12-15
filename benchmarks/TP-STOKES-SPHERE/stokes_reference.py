"""Analytical drag for a rigid sphere in a concentric no-slip spherical cavity."""
import math


def stokes_container_factor(a: float, L: float) -> float:
    """Return F_cavity/F_unbounded for 0 < a < L (quasisteady Stokes flow).

    Keh & Chou, Chemical Engineering Science 59 (2004), 407-415,
    doi:10.1016/j.ces.2003.10.006, Eqs. (17)-(18): the published M is
    mobility F_unbounded/F_cavity, not drag. Factor the reciprocal to
    avoid catastrophic cancellation as the gap closes.
    """
    if not (math.isfinite(a) and math.isfinite(L) and 0 < a < L):
        raise ValueError("require finite radii 0 < a < L")
    x = a / L
    gap = (L - a) / L
    return 4 * (1 + x + x**2 + x**3 + x**4) / (gap**3 * (4*x**2 + 7*x + 4))
