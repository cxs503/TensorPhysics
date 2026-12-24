"""Discrete power identity for the Ladd momentum-exchange (bounce-back) coupling.

Campaign node ``p9047seed-n09``: the n07 audit established that the momentum
contract is structural (round-off) while the energy contract fails at the
percent level (152 % / 15.6 % / 91.3 % on the three campaign cases).  This
module derives the **exact discrete power identity** for the bounce-back link
and books the interface power as an *independent sum* (not a post-hoc
residual), so that the energy budget can be closed term-by-term.

Exact identity per blocked link (fluid node ``x``, direction ``i``, wall
velocity ``u_w``)
----------------------------------------------------------
The arriving (post-collision) population is ``f_i``; the reflected population
is ``f_opp = f_i - corr`` with the moving-wall correction
``corr = 2 w_i rho (c_i . u_w) / cs^2``.  The momentum impulse handed to the
wall is

    dP = 2 c_i f_i - corr c_i = 2 c_i f_i - 2 w_i rho (c_i.u_w) c_i / cs^2

and the **mechanical power** (rate at which the fluid does work on the wall)
is

    P_mech = dP . u_w = 2 f_i (c_i.u_w) - 2 w_i rho (c_i.u_w)^2 / cs^2.

The **symmetric (Ladd) form** follows from ``f_opp = f_i - corr``:

    0.5 (f_i + f_opp) = f_i - w_i rho (c_i.u_w) / cs^2

so that

    P_mech = 2 * 0.5 (f_i + f_opp) (c_i . u_w)          (exact, verified to
                                                         round-off in tests)

The **lattice energy flux** (what the lattice actually loses at the link) is

    P_lat = E_i corr = 2 w_i^2 rho (c_i . u_w),        E_i = 0.5 |c_i|^2.

The **non-equilibrium boundary power** is the difference

    P_neq = P_mech - P_lat,

which is the part of the mechanical power that is *not* carried by the lattice
energy flux.  It is O(f^neq) and is the channel that the n07 audit could not
close: the continuum dissipation estimate ``sum 2 mu S:S`` does not see it,
and the lattice energy flux does not carry it.

Ledger lines (per step, accumulated over the audit window)
-----------------------------------------------------------
* ``P_in``      -- external work on the system (ship / walls / prescribed
                   forces), already booked by n07.
* ``P_kin``     -- change of system kinetic energy (fluid + floes).
* ``P_int``     -- contact potential energy change (internal, conservative).
* ``P_iface``   -- interface power, booked as the *independent sum*
                   ``sum_links 2 * 0.5 (f_i + f_opp) (c_i.u_w)`` (mechanical)
                   and ``sum_links E_i corr`` (lattice); the difference is
                   ``P_neq``.
* ``dissipation`` -- ``sum 2 mu S:S`` (continuum estimate, calibrated).

The energy budget is then

    P_kin + P_int = P_in - dissipation + P_iface_mech + P_neq
                   + (mass repair) + (node conversion)

and the residual is the part that is not accounted for.  The **negative
control** (C5) switches off ``P_neq`` (i.e. books only the lattice energy flux)
and must reproduce the n07 residual (152 % +/- 5 % on the floe case) to
confirm the attribution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

__all__ = [
    "PowerIdentity",
    "link_power",
    "power_residual",
]


@dataclass
class PowerIdentity:
    """Per-step power-identity bookkeeping for one bounce-back link set.

    All quantities are in lattice units (``dt = 1``).  The ``*_mech`` fields
    are the mechanical power (continuum quantity); the ``*_lat`` fields are
    the lattice energy flux (what the lattice actually loses); the ``*_neq``
    fields are the difference (the non-equilibrium boundary power).
    """

    # mechanical power (dP . u_w), per particle index
    particle_mech: Dict[int, float] = field(default_factory=dict)
    # lattice energy flux (E_i corr), per particle index
    particle_lat: Dict[int, float] = field(default_factory=dict)
    # outer-wall mechanical power
    wall_mech: float = 0.0
    # outer-wall lattice energy flux
    wall_lat: float = 0.0

    @property
    def total_mech(self) -> float:
        return sum(self.particle_mech.values()) + self.wall_mech

    @property
    def total_lat(self) -> float:
        return sum(self.particle_lat.values()) + self.wall_lat

    @property
    def total_neq(self) -> float:
        return self.total_mech - self.total_lat

    def as_dict(self) -> dict:
        return {
            "particle_mech": {str(k): v for k, v in self.particle_mech.items()},
            "particle_lat": {str(k): v for k, v in self.particle_lat.items()},
            "wall_mech": self.wall_mech,
            "wall_lat": self.wall_lat,
            "total_mech": self.total_mech,
            "total_lat": self.total_lat,
            "total_neq": self.total_neq,
        }


def link_power(f_i: float, f_opp: float, w_i: float, rho: float,
               c_i_dot_uw: float, cs2: float, e_i: float) -> tuple:
    """Return ``(P_mech, P_lat, P_neq)`` for one blocked link.

    Parameters
    ----------
    f_i : arriving (post-collision) population in direction ``i``.
    f_opp : reflected population (``f_i - corr``).
    w_i : lattice weight of direction ``i``.
    rho : density at the fluid node.
    c_i_dot_uw : ``c_i . u_w`` (lattice velocity dot wall velocity).
    cs2 : lattice sound speed squared (``1/3`` for D2Q9).
    e_i : lattice energy weight ``0.5 |c_i|^2``.
    """
    corr = 2.0 * w_i * rho * c_i_dot_uw / cs2
    # mechanical power: dP . u_w = 2 f_i (c_i.u_w) - 2 w_i rho (c_i.u_w)^2 / cs^2
    p_mech = 2.0 * f_i * c_i_dot_uw - 2.0 * w_i * rho * c_i_dot_uw ** 2 / cs2
    # symmetric form: 2 * 0.5 (f_i + f_opp) (c_i.u_w)  -- identical to p_mech
    p_sym = 2.0 * 0.5 * (f_i + f_opp) * c_i_dot_uw
    # lattice energy flux: E_i corr
    p_lat = e_i * corr
    return p_mech, p_lat, p_mech - p_lat


def power_residual(delta_e: float, work_in: float, dissipation: float,
                   p_iface_mech: float, p_neq: float,
                   e_conv: float, e_mass: float,
                   gain: float = 1.0) -> float:
    """Energy-budget residual with the interface power booked independently.

    The budget is

        delta_e = work_in - gain * dissipation + p_iface_mech + p_neq
                  + e_conv + e_mass + residual

    so the residual is

        residual = delta_e - work_in + gain * dissipation
                   - p_iface_mech - p_neq - e_conv - e_mass

    and the relative residual is ``|residual| / escale`` with
    ``escale = max(|dissipation|, |work_in|, |delta_e|, 1e-30)``.

    Setting ``p_neq = 0`` (the negative control) reproduces the n07 budget,
    which is the attribution test (C5).
    """
    escale = max(abs(dissipation), abs(work_in), abs(delta_e), 1e-30)
    residual = (delta_e - work_in + gain * dissipation
                - p_iface_mech - p_neq - e_conv - e_mass)
    return float(abs(residual) / escale)
