"""(c) Ship motion response (RAO) in the wave-ice coupled field.

Model
-----
The ship is represented by a linear heave oscillator (natural frequency
omega_n, open-water damping ratio zeta_open).  In open water the heave
Response Amplitude Operator (motion amplitude per unit wave amplitude) is

    RAO_open(omega) = 1 / sqrt( (1 - r^2)^2 + (2 zeta_open r)^2 ),
    r = omega / omega_n

In the ice field two corrections are applied:

1. Local wave attenuation: the wave amplitude at the ship (distance x_ship
   into the field) is a_ship = a_0 exp(-alpha x_ship).
2. Ice-field damping: the ice adds a damping ratio zeta_ice, so the
   corrected RAO uses zeta_total = zeta_open + zeta_ice.

The ship heave motion amplitude is then

    X(omega) = RAO_ice(omega) * a_0 * exp(-alpha x_ship),
    RAO_ice(omega) = 1 / sqrt( (1 - r^2)^2 + (2 zeta_total r)^2 ).

Negative control C4: as H -> 0 (a_0 = H/2 -> 0) the motion -> 0 (still
water level), to machine precision.
"""

from __future__ import annotations

import numpy as np


def rao_open(omega: float, omega_n: float, zeta: float) -> float:
    """Open-water heave RAO (dimensionless, per unit wave amplitude)."""
    if omega_n <= 0:
        raise ValueError("omega_n must be > 0")
    r = omega / omega_n
    return float(1.0 / np.sqrt((1.0 - r**2) ** 2 + (2.0 * zeta * r) ** 2))


def rao_ice(omega: float, omega_n: float, zeta_open: float, zeta_ice: float) -> float:
    """Ice-corrected heave RAO: open-water form with zeta_open + zeta_ice."""
    return rao_open(omega, omega_n, zeta_open + zeta_ice)


def ship_motion(a_0: float, omega: float, omega_n: float,
                zeta_open: float, zeta_ice: float, alpha: float,
                x_ship: float = 1000.0) -> dict:
    """Heave motion amplitude of the ship in the ice field.

    Parameters
    ----------
    a_0 : incident wave amplitude [m] (a_0 = H/2)
    omega : wave angular frequency [rad/s]
    omega_n : ship heave natural frequency [rad/s]
    zeta_open : open-water damping ratio [-]
    zeta_ice : additional ice-field damping ratio [-]
    alpha : total attenuation coefficient [1/m]
    x_ship : ship distance into the ice field [m]

    Returns a dict with the local wave amplitude, both RAOs and the motion
    amplitude X [m].
    """
    a_ship = a_0 * float(np.exp(-alpha * x_ship))
    rao_o = rao_open(omega, omega_n, zeta_open)
    rao_i = rao_ice(omega, omega_n, zeta_open, zeta_ice)
    X = rao_i * a_ship
    return {
        "a_0": float(a_0),
        "a_ship": float(a_ship),
        "rao_open": float(rao_o),
        "rao_ice": float(rao_i),
        "X": float(X),
        "x_ship": float(x_ship),
    }
