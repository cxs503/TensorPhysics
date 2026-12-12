"""Spherical mesh generator for solid_fem.

Generates a structured hex8 mesh in spherical coordinates, mapped to
Cartesian space. The mesh can represent:
- A solid sphere (r from 0 to R)
- A spherical shell (r from a to R)
- The fluid domain outside a sphere (r from a to R)

Radial grading
--------------
For exterior-flow problems (e.g. Stokes flow past a sphere) the velocity
gradient is largest near the body and decays algebraically into the far
field.  A *uniform* radial spacing therefore wastes resolution in the far
field and starves the near field.  ``radial_ratio`` enables a geometric
(exponential) grading ``r_i = a * q**i`` with a constant ratio
``q = (b / a) ** (1 / n_radial)`` so that the first layer hugs the body
(thickness ``a * (q - 1)``) and the layers grow smoothly toward the outer
boundary.  Pass ``radial_ratio=None`` (the default) for the legacy uniform
grading.
"""
import numpy as np
from dataclasses import dataclass
from typing import Sequence

from .mesh import SolidMesh, promote_hex8_to_hex20


def _radial_nodes(a: float, b: float, n_radial: int, radial_ratio: float | None) -> np.ndarray:
    """Radial node locations.

    ``radial_ratio is None`` -> uniform ``linspace`` (legacy behaviour).
    Otherwise a geometric grading with constant ratio ``q = (b/a)**(1/n)``.
    """
    if radial_ratio is None:
        return np.linspace(a, b, n_radial + 1)
    # Geometric grading.  The ratio is fixed by the end conditions so the
    # grading is smooth and the first layer thickness is a*(q-1).
    q = (b / a) ** (1.0 / n_radial)
    rs = a * q ** np.arange(n_radial + 1)
    rs[-1] = b  # snap the outer node exactly onto b
    return rs


def spherical_mesh(
    a: float = 0.0,
    b: float = 1.0,
    n_radial: int = 4,
    n_theta: int = 12,
    n_phi: int = 24,
    element: str = "hex8",
    radial_ratio: float | None = None,
) -> SolidMesh:
    """Generate a structured hex8 mesh in spherical coordinates.

    Parameters
    ----------
    a : float
        Inner radius. If a = 0, generates a solid sphere.
    b : float
        Outer radius.
    n_radial : int
        Number of elements in radial direction.
    n_theta : int
        Number of elements in polar angle direction (0 to pi).
    n_phi : int
        Number of elements in azimuthal angle direction (0 to 2pi).
    element : str
        Element type ("hex8" or "hex20").
    radial_ratio : float or None
        If not None, a geometric radial grading is used (see module docstring).
        The value itself is only a flag; the ratio is derived from a, b and
        n_radial so the grading always spans [a, b].

    Returns
    -------
    SolidMesh
        Structured hex8 mesh in Cartesian coordinates.
    """
    if not (0.0 <= a < b):
        raise ValueError(f"require 0 <= a < b, got a={a}, b={b}")
    if radial_ratio is not None and a <= 0.0:
        raise ValueError("geometric radial grading requires a > 0")

    # Generate grid in spherical coordinates
    rs = _radial_nodes(a, b, n_radial, radial_ratio)
    thetas = np.linspace(0.0, np.pi, n_theta + 1)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)

    # Create nodes in Cartesian coordinates
    nodes = []
    for k in range(n_phi + 1):
        for j in range(n_theta + 1):
            for i in range(n_radial + 1):
                r = rs[i]
                theta = thetas[j]
                phi = phis[k]

                # Spherical to Cartesian
                x = r * np.sin(theta) * np.cos(phi)
                y = r * np.sin(theta) * np.sin(phi)
                z = r * np.cos(theta)

                nodes.append([x, y, z])

    nodes = np.array(nodes)

    # Create connectivity
    def nid(i: int, j: int, k: int) -> int:
        """Node index for grid point (i, j, k)."""
        return (k * (n_theta + 1) + j) * (n_radial + 1) + i

    conn = []
    for k in range(n_phi):
        for j in range(n_theta):
            for i in range(n_radial):
                conn.append([
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ])

    mesh = SolidMesh(element="hex8", nodes=nodes, connectivity=np.array(conn))

    if element.lower() == "hex20":
        mesh = promote_hex8_to_hex20(mesh)

    return mesh


def spherical_shell_mesh(
    a: float = 0.01,
    b: float = 0.1,
    n_radial: int = 4,
    n_theta: int = 12,
    n_phi: int = 24,
    element: str = "hex8",
    radial_ratio: float | None = None,
) -> SolidMesh:
    """Generate a mesh of the fluid domain outside a sphere.

    This is a convenience function for Stokes flow past a sphere.
    The inner surface (r = a) is the sphere surface, and the outer
    surface (r = b) is the domain boundary.

    Parameters
    ----------
    a : float
        Sphere radius.
    b : float
        Domain outer radius.
    n_radial : int
        Number of elements in radial direction.
    n_theta : int
        Number of elements in polar angle direction (0 to pi).
    n_phi : int
        Number of elements in azimuthal angle direction (0 to 2pi).
    element : str
        Element type.
    radial_ratio : float or None
        If not None, use a geometric radial grading (fine near the sphere).

    Returns
    -------
    SolidMesh
        Structured hex8 mesh of the spherical shell.
    """
    return spherical_mesh(a, b, n_radial, n_theta, n_phi, element, radial_ratio)
