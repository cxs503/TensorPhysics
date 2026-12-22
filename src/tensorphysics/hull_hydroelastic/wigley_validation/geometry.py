"""Wigley hull geometry for hydroelasticity validation.

The Wigley III hull is a standard mathematical hull form defined by:

    y(x, z) = B/2 · [1 - (2x/L)²] · [1 + 0.2(2x/L)²] · [1 - (z/T)²]

where:
- L = length, B = beam, T = draught
- x ∈ [-L/2, L/2] (longitudinal), z ∈ [-T, 0] (vertical, z=0 at waterline)

The block coefficient is analytically Cb = 0.4444...

This module provides:
- Wigley hull surface panel generation
- Waterplane width distribution b(x)
- Cross-section properties at each station
- ShipGirder-compatible interface for the hull-girder model
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from ...hullgirder.model import ShipGirder, RHO_WATER, GRAVITY

__all__ = [
    "WigleyHull",
    "wigley_iii_geometry",
    "wigley_iii_y",
    "wigley_iii_block_coefficient",
    "wigley_waterplane_width",
    "wigley_cross_section",
]


def wigley_iii_y(x: np.ndarray, z: np.ndarray, L: float = 3.0, B: float = 0.5,
                 T: float = 0.3125) -> np.ndarray:
    """Wigley III hull half-breadth at given (x, z).

    Parameters
    ----------
    x : np.ndarray
        Longitudinal coordinates (m).
    z : np.ndarray
        Vertical coordinates (m), z=0 at waterline.
    L, B, T : float
        Hull length, beam, and draught.

    Returns
    -------
    np.ndarray
        Half-breadth y (m).
    """
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    x_norm = 2.0 * x / L
    z_norm = z / T
    y = (B / 2.0) * (1.0 - x_norm ** 2) * (1.0 + 0.2 * x_norm ** 2) * (1.0 - z_norm ** 2)
    return np.maximum(y, 0.0)


def wigley_iii_block_coefficient() -> float:
    """Analytical block coefficient of Wigley III hull.

    Integration of the volume:
        V = 4 * integral_{-L/2}^{L/2} integral_{-T}^{0} y(x,z) dz dx
        V = 4 * B * T * L * integral_{-1}^{1} (1-u^2)(1+0.2u^2)/2 du * integral_{-1}^{0} (1-v^2) dv / 2

    The analytical result is Cb = 8/18 = 4/9 ≈ 0.4444.
    """
    return 4.0 / 9.0


def wigley_iii_geometry(L: float = 3.0, B: float = 0.5, T: float = 0.3125,
                        nx: int = 30, nz: int = 15) -> dict:
    """Generate a panel mesh for the Wigley III hull.

    Parameters
    ----------
    L, B, T : float
        Hull length, beam, and draught.
    nx, nz : int
        Number of panels in x and z directions (per side).

    Returns
    -------
    dict
        Panel data with keys: x, y, z, nx, ny, nz, area, n_panels, L, B, T.
    """
    x_edges = np.linspace(-L / 2, L / 2, nx + 1)
    z_edges = np.linspace(-T, 0, nz + 1)

    centroids_x, centroids_y, centroids_z = [], [], []
    normals_x, normals_y, normals_z = [], [], []
    areas = []

    for i in range(nx):
        x1, x2 = x_edges[i], x_edges[i + 1]
        x_c = 0.5 * (x1 + x2)
        dx = x2 - x1

        for j in range(nz):
            z1, z2 = z_edges[j], z_edges[j + 1]
            z_c = 0.5 * (z1 + z2)
            dz = z2 - z1

            y11 = wigley_iii_y(np.array([x1]), np.array([z1]), L, B, T)[0]
            y12 = wigley_iii_y(np.array([x1]), np.array([z2]), L, B, T)[0]
            y21 = wigley_iii_y(np.array([x2]), np.array([z1]), L, B, T)[0]
            y22 = wigley_iii_y(np.array([x2]), np.array([z2]), L, B, T)[0]

            y_c = 0.25 * (y11 + y12 + y21 + y22)

            dy_dx = (y21 + y22 - y11 - y12) / (2 * dx) if dx > 0 else 0
            dy_dz = (y12 + y22 - y11 - y21) / (2 * dz) if dz > 0 else 0

            norm = np.sqrt(dy_dx ** 2 + 1 + dy_dz ** 2)
            nx_val = -dy_dx / norm
            ny_val = 1.0 / norm
            nz_val = -dy_dz / norm

            area = dx * dz * np.sqrt(1 + dy_dx ** 2 + dy_dz ** 2)

            centroids_x.append(x_c)
            centroids_y.append(y_c)
            centroids_z.append(z_c)
            normals_x.append(nx_val)
            normals_y.append(ny_val)
            normals_z.append(nz_val)
            areas.append(area)

    return {
        'x': np.array(centroids_x),
        'y': np.array(centroids_y),
        'z': np.array(centroids_z),
        'nx': np.array(normals_x),
        'ny': np.array(normals_y),
        'nz': np.array(normals_z),
        'area': np.array(areas),
        'n_panels': len(areas),
        'L': L,
        'B': B,
        'T': T,
    }


def wigley_waterplane_width(x: np.ndarray, L: float = 3.0, B: float = 0.5) -> np.ndarray:
    """Waterplane width b(x) of the Wigley hull at z=0.

    At the waterline (z=0), the half-breadth is:
        y(x, 0) = B/2 · [1 - (2x/L)²] · [1 + 0.2(2x/L)²]

    So the full width is b(x) = 2y(x, 0).
    """
    x = np.asarray(x, dtype=float)
    x_norm = 2.0 * x / L
    return B * (1.0 - x_norm ** 2) * (1.0 + 0.2 * x_norm ** 2)


def wigley_cross_section(x: np.ndarray, L: float = 3.0, B: float = 0.5,
                         T: float = 0.3125, n_points: int = 20) -> np.ndarray:
    """Cross-section half-breadth profile at given x stations.

    Returns the half-breadth y at each z level for each x station.

    Parameters
    ----------
    x : np.ndarray
        Longitudinal stations (m).
    L, B, T : float
        Hull dimensions.
    n_points : int
        Number of vertical points per section.

    Returns
    -------
    np.ndarray
        Shape (n_x, n_points) of half-breadth values.
    """
    x = np.asarray(x, dtype=float)
    z = np.linspace(-T, 0, n_points)
    x_grid, z_grid = np.meshgrid(x, z, indexing='ij')
    return wigley_iii_y(x_grid, z_grid, L, B, T)


@dataclass(frozen=True)
class WigleyHull:
    """Wigley III hull form for hydroelasticity validation.

    Parameters
    ----------
    L, B, T : float
        Hull length, beam, and draught.
    n_girder_nodes : int
        Number of nodes for the hull-girder idealisation.
    n_panel_x, n_panel_z : int
        Number of panels for the BEM surface mesh (per side).
    """
    L: float = 3.0
    B: float = 0.5
    T: float = 0.3125
    n_girder_nodes: int = 101
    n_panel_x: int = 30
    n_panel_z: int = 15

    @property
    def block_coefficient(self) -> float:
        return wigley_iii_block_coefficient()

    @property
    def displacement_volume(self) -> float:
        return self.L * self.B * self.T * self.block_coefficient

    @property
    def displacement_mass(self) -> float:
        return RHO_WATER * self.displacement_volume

    def waterplane_width(self, x: np.ndarray | None = None) -> np.ndarray:
        """Waterplane width b(x)."""
        if x is None:
            x = self.girder_grid()
        return wigley_waterplane_width(x, self.L, self.B)

    def girder_grid(self) -> np.ndarray:
        """Hull-girder beam grid."""
        return np.linspace(-0.5 * self.L, 0.5 * self.L, self.n_girder_nodes)

    def cross_section(self, x: np.ndarray | None = None, n_points: int = 20) -> np.ndarray:
        """Cross-section half-breadth profile."""
        if x is None:
            x = self.girder_grid()
        return wigley_cross_section(x, self.L, self.B, self.T, n_points)

    def panel_mesh(self) -> dict:
        """BEM surface panel mesh."""
        return wigley_iii_geometry(self.L, self.B, self.T,
                                   self.n_panel_x, self.n_panel_z)

    def girder(self) -> ShipGirder:
        """ShipGirder idealisation of the Wigley hull."""
        # For Wigley, the section modulus is estimated from the hull form
        # S_M ≈ B * T^2 * Cb (simplified box-girder approximation)
        S_M = self.B * self.T ** 2 * self.block_coefficient * 2.0
        return ShipGirder(
            length=self.L,
            breadth=self.B,
            draught=self.T,
            block_coefficient=self.block_coefficient,
            depth=self.T,  # Wigley is a mathematical hull, depth ≈ draught
            section_modulus=S_M,
            yield_stress=235.0e6,
            plate_slenderness=1.5,
            n_nodes=self.n_girder_nodes,
            waterplane_exponent=2.0,  # Wigley has a specific waterplane shape
        )

    def as_dict(self) -> dict:
        g = self.girder()
        return {
            "name": "Wigley_III",
            "length_m": self.L,
            "breadth_m": self.B,
            "draught_m": self.T,
            "depth_m": self.T,
            "block_coefficient": self.block_coefficient,
            "displacement_t": self.displacement_mass / 1000.0,
            "waterplane_coefficient": g.waterplane_coefficient,
            "section_modulus_m3": self.B * self.T ** 2 * self.block_coefficient * 2.0,
            "n_girder_nodes": self.n_girder_nodes,
            "n_panels": self.n_panel_x * self.n_panel_z * 2,  # both sides
        }
