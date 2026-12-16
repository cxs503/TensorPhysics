"""Refinement map and Richardson order estimate for the momentum audit.

Refinement keeps the *physics* fixed and the *lattice* healthy, which is what
makes a convergence order meaningful:

============================  =====================================================
box length                    ``L = 0.1 m``            (fixed)
reference speed               ``U = 0.01 m/s``         (fixed)
kinematic viscosity           ``nu = 1e-5 m^2/s``       (fixed -> fixed Re = 100)
lattice Mach                  ``U dt / dx = 0.02``      (fixed, incompressible)
physical window               ``T = 0.5 s``             (fixed)
============================  =====================================================

Consequences: ``dx = L/n``, ``dt = u_lat dx / U``, ``nu_lat = nu dt / dx^2``,
``tau = 1/2 + 3 nu_lat`` and ``steps = T / dt``.  Time and space are therefore
refined together (convective scaling) and the temporal error is ``O(dx)``, so an
order of at least one is what a *first-order* scheme delivers -- the criterion
``p >= 1`` is a lower bound, not a target.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["RefinementLevel", "refinement_levels", "richardson_order", "richardson_residuals"]


@dataclass(frozen=True)
class RefinementLevel:
    name: str
    n: int
    dx: float
    dt: float
    tau: float
    nu_lat: float
    steps: int
    u_lat: float
    length: float
    speed: float
    viscosity: float
    window: float

    @property
    def cells(self) -> int:
        return self.n * self.n

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "n": self.n,
            "dx_m": self.dx,
            "dt_s": self.dt,
            "tau": self.tau,
            "nu_lattice": self.nu_lat,
            "steps": self.steps,
            "u_lattice": self.u_lat,
            "physical": {
                "length_m": self.length,
                "speed_m_s": self.speed,
                "viscosity_m2_s": self.viscosity,
                "window_s": self.window,
            },
        }


def refinement_levels(
    ns=(64, 96, 128),
    *,
    length: float = 0.1,
    speed: float = 0.01,
    viscosity: float = 1e-5,
    u_lat: float = 0.02,
    window: float = 0.5,
) -> list[RefinementLevel]:
    """Build the three audit levels; consecutive refinement ratios may differ."""
    levels = []
    for n in ns:
        dx = length / n
        dt = u_lat * dx / speed
        nu_lat = viscosity * dt / dx ** 2
        tau = 0.5 + 3.0 * nu_lat
        steps = int(round(window / dt))
        levels.append(
            RefinementLevel(
                name=f"n{n}", n=int(n), dx=dx, dt=dt, tau=tau, nu_lat=nu_lat,
                steps=steps, u_lat=u_lat, length=length, speed=speed,
                viscosity=viscosity, window=window,
            )
        )
    return levels


def _log_abs_expm1(x: float) -> float:
    return x + math.log1p(-math.exp(-x)) if x > 50.0 else math.log(abs(math.expm1(x)))


def richardson_order(values, ratio: float, *, fine_ratio: float | None = None) -> float:
    """Observed order for coarse/medium and medium/fine refinement ratios.

    For unequal ratios r1, r2, solve |d2/d1| =
    |(1 - r2**(-p)) / (r1**p - 1)|; equal ratios retain the closed form.
    Nonmonotone or nonfinite data do not establish an order.
    """
    q = [float(v) for v in values]
    if len(q) != 3:
        raise ValueError("richardson_order needs exactly three grid levels")
    r1 = float(ratio)
    r2 = r1 if fine_ratio is None else float(fine_ratio)
    if not all(math.isfinite(r) and r > 1.0 for r in (r1, r2)):
        raise ValueError("refinement ratios must be finite and greater than one")
    d1, d2 = q[1] - q[0], q[2] - q[1]
    if not all(math.isfinite(d) and d != 0.0 for d in (d1, d2)) or (d1 > 0) != (d2 > 0):
        return float("nan")
    target = math.log(abs(d2)) - math.log(abs(d1))
    a, b = math.log(r1), math.log(r2)
    if r1 == r2:
        return -target / a

    def log_ratio(p):
        if p == 0.0:
            return math.log(b) - math.log(a)
        return _log_abs_expm1(-p * b) - _log_abs_expm1(p * a)

    # The log difference ratio decreases strictly with p. Bracket, then bisect.
    lo, hi = -1.0, 1.0
    for _ in range(64):
        if log_ratio(lo) >= target >= log_ratio(hi):
            break
        lo *= 2.0
        hi *= 2.0
    else:
        return float("nan")
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if log_ratio(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def richardson_residuals(values, ratio: float, *, fine_ratio: float | None = None):
    """Return order, extrapolated value and residuals using the fine ratio."""
    q = [float(v) for v in values]
    p = richardson_order(q, ratio, fine_ratio=fine_ratio)
    if not math.isfinite(p) or abs(p) < 1e-12:
        return p, float("nan"), [float("nan")] * 3
    r2 = ratio if fine_ratio is None else fine_ratio
    x = p * math.log(r2)
    # Avoid overflow in expm1 for very large positive orders.
    correction = 0.0 if x > 709.0 else (q[2] - q[1]) / math.expm1(x)
    q_ref = q[2] + correction
    if not math.isfinite(q_ref):
        return p, float("nan"), [float("nan")] * 3
    scale = abs(q_ref) if q_ref != 0.0 else 1.0
    res = [abs(v - q_ref) / scale for v in q]
    return p, q_ref, res
