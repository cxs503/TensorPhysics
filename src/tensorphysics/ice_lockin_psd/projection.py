"""Projection of DEM contact forces onto plate nodes (Part B).

Physics
-------
The DEM contact forces are distributed along the hull.  To project them
onto FEM plate nodes, we use shape functions.

For a simply-supported rectangular plate of size ``L x W`` with ``Nx x Ny``
nodes, the shape function for node ``(i, j)`` is

    N_ij(x, y) = sin(i pi x / L) sin(j pi y / W).

The nodal force ``F_ij`` is obtained by integrating the distributed load
``q(x, y)`` against the shape function:

    F_ij = integral(q(x, y) N_ij(x, y) dA).

In the discrete case, we approximate this by summing over contact points:

    F_ij = sum_k q_k N_ij(x_k, y_k) dx_k dy_k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

__all__ = [
    "PlateNodeForceProjection",
    "compute_shape_function",
    "project_dem_forces_to_plate",
]


@dataclass
class PlateNodeForceProjection:
    """Projected nodal forces on a plate."""
    nx: int
    ny: int
    plate_length_m: float
    plate_width_m: float
    nodal_forces: np.ndarray  # shape (nx, ny)
    total_force_n: float
    force_distribution: np.ndarray  # shape (nx, ny) for visualization


def compute_shape_function(
    x: float, y: float,
    i: int, j: int,
    L: float, W: float,
) -> float:
    """Shape function N_ij(x, y) for simply-supported plate."""
    if L <= 0.0 or W <= 0.0:
        raise ValueError("L and W must be positive")
    return np.sin(i * np.pi * x / L) * np.sin(j * np.pi * y / W)


def project_dem_forces_to_plate(
    dem_contacts: "IceContactSeries",  # from dem_ice
    nx: int = 20,
    ny: int = 10,
    plate_length_m: float = 10.0,
    plate_width_m: float = 2.0,
) -> PlateNodeForceProjection:
    """Project DEM contact forces onto plate nodes.

    Parameters
    ----------
    dem_contacts:
        IceContactSeries from dem_ice simulation.
    nx, ny:
        Number of nodes in x and y directions.
    plate_length_m, plate_width_m:
        Plate dimensions.
    """
    if len(dem_contacts.force_n) == 0:
        return PlateNodeForceProjection(
            nx=nx, ny=ny,
            plate_length_m=plate_length_m,
            plate_width_m=plate_width_m,
            nodal_forces=np.zeros((nx, ny)),
            total_force_n=0.0,
            force_distribution=np.zeros((nx, ny)),
        )

    # Create node grid
    x_nodes = np.linspace(0, plate_length_m, nx)
    y_nodes = np.linspace(0, plate_width_m, ny)

    # Initialize nodal forces
    nodal_forces = np.zeros((nx, ny))

    # Project each contact
    n_contacts = len(dem_contacts.force_n)
    for k in range(n_contacts):
        f_k = dem_contacts.force_n[k]
        x_k = dem_contacts.position_m[k] % plate_length_m  # wrap to plate length
        y_k = plate_width_m / 2.0  # assume contact at mid-width for simplicity

        # Sum contributions from all shape functions
        for i in range(nx):
            for j in range(ny):
                N = compute_shape_function(x_k, y_k, i + 1, j + 1, plate_length_m, plate_width_m)
                nodal_forces[i, j] += f_k * N

    # Normalize by number of contacts to get average force distribution
    if n_contacts > 0:
        force_distribution = nodal_forces / n_contacts
    else:
        force_distribution = nodal_forces

    total_force = float(np.sum(nodal_forces))

    return PlateNodeForceProjection(
        nx=nx, ny=ny,
        plate_length_m=plate_length_m,
        plate_width_m=plate_width_m,
        nodal_forces=nodal_forces,
        total_force_n=total_force,
        force_distribution=force_distribution,
    )
