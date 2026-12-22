"""Single-degree-of-freedom structural response to the ice load.

The hull local structure (e.g. a frame + plating panel at the ice
belt) is idealised as a linear SDOF::

    m x'' + c x' + k x = F(t)

integrated with the Newmark-beta method (average acceleration,
unconditionally stable). The hotspot stress is taken as the elastic
spring force divided by an effective section modulus::

    sigma(t) = k * x(t) / W

so that the stress range is proportional to the force range. This is
the "simplified SDOF" path allowed by the task spec (in place of the
full FEM n05 interface).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class SDOF:
    """Linear SDOF structural model.

    Parameters
    ----------
    mass_kg : float
        Effective modal mass (kg).
    stiffness_n_m : float
        Effective stiffness (N/m).
    damping_ratio : float
        Structural damping ratio (ice-loaded hulls: 0.02-0.05).
    section_modulus_m3 : float
        Effective section modulus W (m^3) converting spring force to
        hotspot stress.
    """

    mass_kg: float = 2.0e5
    stiffness_n_m: float = 1.0e9
    damping_ratio: float = 0.03
    section_modulus_m3: float = 0.05

    @property
    def omega(self) -> float:
        return np.sqrt(self.stiffness_n_m / self.mass_kg)

    @property
    def f_nat_hz(self) -> float:
        return self.omega / (2.0 * np.pi)


def sdo_response(
    sdo: SDOF, t: np.ndarray, f_mn: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the SDOF and return ``(t, sigma_mpa)``.

    ``f_mn`` is the driving force in MN; the returned stress is in
    MPa (N/mm^2 == MPa).
    """
    dt = float(t[1] - t[0])
    m = sdo.mass_kg
    k = sdo.stiffness_n_m
    c = 2.0 * sdo.damping_ratio * np.sqrt(k * m)

    # Newmark-beta, average acceleration (unconditionally stable).
    beta = 0.25
    gamma = 0.5
    k_eff = k + m / (beta * dt * dt) + gamma * c / (beta * dt)

    f_n = 1.0e6 * np.asarray(f_mn, dtype=float)  # MN -> N
    x = np.zeros(t.size)
    v = np.zeros(t.size)
    acc = np.zeros(t.size)
    acc[0] = f_n[0] / m  # zero initial displacement/velocity

    for i in range(t.size - 1):
        f_eff = (
            f_n[i + 1]
            + m * (x[i] / (beta * dt * dt) + v[i] * gamma / (beta * dt) + acc[i] / (beta * dt))
            + c * (v[i] * (1.0 / (2.0 * beta) - 1.0) + acc[i] * dt * (gamma / beta - 1.0))
        )
        x[i + 1] = f_eff / k_eff
        acc[i + 1] = (
            (x[i + 1] - x[i]) / (beta * dt * dt)
            - v[i] * gamma / (beta * dt)
            - acc[i] / (beta * dt)
        )
        v[i + 1] = v[i] + dt * ((1.0 - gamma) * acc[i] + gamma * acc[i + 1])

    # Hotspot stress: spring force / section modulus.
    spring_force_n = k * x  # N
    sigma_mpa = spring_force_n / (sdo.section_modulus_m3 * 1.0e6)  # N/m^3 -> MPa
    return t, sigma_mpa
