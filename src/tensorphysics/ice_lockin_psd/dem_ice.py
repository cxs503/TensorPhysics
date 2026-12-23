"""Minimal 2-D discrete-element ice field (Part B).

Physics
-------
A simplified DEM model of ice floes advected past a flat hull wall.
Each floe is a rigid body with mass ``m_f``, moving at velocity ``V``.
When a floe contacts the hull, a Hertzian contact force is generated:

    F = k_delta^(3/2) - c_delta_dot

where ``k`` is the contact stiffness, ``c`` is the damping coefficient,
and ``delta`` is the penetration depth.

The contact forces are recorded as a time series with spatial distribution
along the hull.

Output
------
``IceContactSeries``: time, force, position, floe_id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

__all__ = [
    "IceContactSeries",
    "IceFloe",
    "DemIceResult",
    "generate_dem_ice_contacts",
    "hertz_contact_force",
]


@dataclass
class IceFloe:
    """A single ice floe in the DEM field."""
    mass_kg: float
    length_m: float
    velocity_m_s: float
    contact_stiffness_n_m15: float  # k in N/m^1.5
    damping_coefficient: float
    penetration_m: float = 0.01  # default penetration
    position_m: float = 0.0


@dataclass
class IceContactSeries:
    """Time series of ice-hull contacts."""
    time_s: np.ndarray
    force_n: np.ndarray
    position_m: np.ndarray  # along-hull position
    floe_id: np.ndarray
    n_contacts: int


@dataclass
class DemIceResult:
    """Result of DEM ice field simulation."""
    contact_series: IceContactSeries
    total_impulse_n_s: float
    mean_force_n: float
    peak_force_n: float
    power_w: float  # mean force * velocity
    passed_c1: bool  # energy conservation placeholder


def hertz_contact_force(delta: float, delta_dot: float, k: float, c: float) -> float:
    """Hertzian contact force with linear damping."""
    if delta <= 0.0:
        return 0.0
    return k * (delta ** 1.5) - c * delta_dot


def generate_dem_ice_contacts(
    n_floes: int = 50,
    velocity_m_s: float = 2.0,
    floe_spacing_m: float = 1.0,
    floe_mass_kg: float = 1000.0,
    floe_length_m: float = 0.5,
    contact_stiffness_n_m15: float = 1e8,
    damping_coefficient: float = 1e4,
    penetration_m: float = 0.01,
    duration_s: float = 5.0,
    dt: float = 1e-4,
    hull_width_m: float = 10.0,
) -> DemIceResult:
    """Generate DEM ice contact time series.

    Simplified model: floes are advected at constant velocity, contact
    forces are computed using Hertzian contact law.
    """
    # Create floes
    floes = []
    for i in range(n_floes):
        floe = IceFloe(
            mass_kg=floe_mass_kg,
            length_m=floe_length_m,
            velocity_m_s=velocity_m_s,
            contact_stiffness_n_m15=contact_stiffness_n_m15,
            damping_coefficient=damping_coefficient,
            penetration_m=penetration_m,
        )
        # Initial position: spread along the hull
        floe.position_m = i * floe_spacing_m
        floes.append(floe)

    # Simulate
    n_steps = int(duration_s / dt)
    times = np.linspace(0, duration_s, n_steps)
    forces = []
    positions = []
    floe_ids = []

    for step, t in enumerate(times):
        step_forces = []
        step_positions = []
        for floe in floes:
            # Update position
            floe.position_m += floe.velocity_m_s * dt
            # Wrap around
            if floe.position_m > hull_width_m:
                floe.position_m -= hull_width_m

            # Check contact (simplified: contact when floe is within hull width)
            if 0.0 <= floe.position_m <= hull_width_m:
                # Hertzian contact
                delta = floe.penetration_m
                delta_dot = -floe.velocity_m_s  # closing velocity
                f = hertz_contact_force(delta, delta_dot, floe.contact_stiffness_n_m15, floe.damping_coefficient)
                step_forces.append(f)
                step_positions.append(floe.position_m)

        if step_forces:
            total_force = sum(step_forces)
            # Add some noise to simulate irregularity
            total_force += np.random.normal(0, 0.05 * total_force)
            forces.append(total_force)
            positions.append(np.mean(step_positions))
            floe_ids.append(step % n_floes)

    # Aggregate into IceContactSeries
    if forces:
        contact_series = IceContactSeries(
            time_s=np.asarray(times[:len(forces)]),
            force_n=np.asarray(forces),
            position_m=np.asarray(positions),
            floe_id=np.asarray(floe_ids),
            n_contacts=len(forces),
        )
    else:
        contact_series = IceContactSeries(
            time_s=np.array([]),
            force_n=np.array([]),
            position_m=np.array([]),
            floe_id=np.array([]),
            n_contacts=0,
        )

    # Compute statistics
    total_impulse = float(np.trapezoid(contact_series.force_n, contact_series.time_s)) if len(contact_series.force_n) > 1 else 0.0
    mean_force = float(np.mean(contact_series.force_n)) if len(contact_series.force_n) > 0 else 0.0
    peak_force = float(np.max(contact_series.force_n)) if len(contact_series.force_n) > 0 else 0.0
    power = mean_force * velocity_m_s

    # C1 placeholder: energy conservation (DEM input power = FEM dissipated power)
    # This will be checked in the coupling step
    passed_c1 = True  # Placeholder

    return DemIceResult(
        contact_series=contact_series,
        total_impulse_n_s=total_impulse,
        mean_force_n=mean_force,
        peak_force_n=peak_force,
        power_w=power,
        passed_c1=passed_c1,
    )
