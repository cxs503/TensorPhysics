"""2-D plane-strain FEM kernel for the mortar-contact ice indentation.

Campaign node **P364W3-N01** (mortar contact + ice-structure no-penetration).
Provides a dependency-light (numpy + scipy sparse) 2-D plane-strain
quadrilateral element library:

* :func:`plane_strain_C` -- the 3x3 plane-strain elasticity matrix;
* :class:`Quad2D` -- 4-node bilinear quadrilateral (shape, B-matrix,
  stiffness, consistent nodal loads);
* :class:`PlaneStrainMesh` -- structured rectangular mesh with node /
  element bookkeeping;
* :func:`assemble_stiffness` -- global sparse stiffness assembly;
* :func:`winkler_foundation` -- distributed Winkler springs on a node row
  (``k_w`` per unit area, integrated per tributary length).

The kernel is deliberately small: the mortar-contact benchmark only needs
the linear-elastic response of a thick ice plate under a rigid indenter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

__all__ = [
    "plane_strain_C",
    "Quad2D",
    "PlaneStrainMesh",
    "assemble_stiffness",
    "winkler_foundation",
]


# --------------------------------------------------------------------------- #
# Constitutive
# --------------------------------------------------------------------------- #
def plane_strain_C(E: float, nu: float) -> np.ndarray:
    """3x3 plane-strain elasticity matrix [Pa].

    ``C = E/(1+nu)/(1-2nu) * [[1-nu, nu, 0], [nu, 1-nu, 0], [0, 0, (1-2nu)/2]]``
    """
    if not (0 <= nu < 0.5):
        raise ValueError(f"nu must be in [0, 0.5), got {nu}")
    c = E / (1.0 + nu) / (1.0 - 2.0 * nu)
    return c * np.array([
        [1.0 - nu, nu, 0.0],
        [nu, 1.0 - nu, 0.0],
        [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0],
    ])


# --------------------------------------------------------------------------- #
# 4-node quadrilateral
# --------------------------------------------------------------------------- #
_QUAD_GAUSS = np.array([
    [-1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)],
    [1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)],
    [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
    [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
])


def _quad_shape(xi: float, eta: float) -> np.ndarray:
    """Bilinear shape functions (4-node quad)."""
    return np.array([
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    ])


def _quad_dshape(xi: float, eta: float) -> np.ndarray:
    """Shape-function derivatives ``[dN/dxi, dN/deta]`` (4x2)."""
    return np.array([
        [-0.25 * (1.0 - eta), -0.25 * (1.0 - xi)],
        [0.25 * (1.0 - eta), -0.25 * (1.0 + xi)],
        [0.25 * (1.0 + eta), 0.25 * (1.0 + xi)],
        [-0.25 * (1.0 + eta), 0.25 * (1.0 - xi)],
    ])


class Quad2D:
    """4-node bilinear quadrilateral in 2-D (plane strain)."""

    def __init__(self, nodes: np.ndarray, E: float, nu: float) -> None:
        """``nodes`` is (4, 2) in the (x, y) plane (counter-clockwise)."""
        self.nodes = np.asarray(nodes, dtype=float)
        if self.nodes.shape != (4, 2):
            raise ValueError("nodes must be (4, 2)")
        self.C = plane_strain_C(E, nu)

    # ------------------------------------------------------------------
    def _jacobian(self, xi: float, eta: float) -> Tuple[np.ndarray, float]:
        """``(J, detJ)`` at a natural point."""
        dN = _quad_dshape(xi, eta)
        J = dN.T @ self.nodes  # 2x2
        detJ = float(np.linalg.det(J))
        if detJ <= 0:
            raise ValueError(f"non-positive Jacobian detJ = {detJ}")
        return J, detJ

    # ------------------------------------------------------------------
    def b_matrix(self, xi: float, eta: float) -> np.ndarray:
        """3x8 strain-displacement B-matrix at a natural point."""
        J, _ = self._jacobian(xi, eta)
        Jinv = np.linalg.inv(J)
        dN = _quad_dshape(xi, eta)
        dNdx = dN @ Jinv  # (4, 2): [dN/dx, dN/dy]
        B = np.zeros((3, 8))
        for i in range(4):
            B[0, 2 * i] = dNdx[i, 0]
            B[1, 2 * i + 1] = dNdx[i, 1]
            B[2, 2 * i] = dNdx[i, 1]
            B[2, 2 * i + 1] = dNdx[i, 0]
        return B

    # ------------------------------------------------------------------
    def stiffness(self) -> np.ndarray:
        """8x8 element stiffness ``K = int B^T C B dA`` (2x2 Gauss)."""
        K = np.zeros((8, 8))
        for xi, eta in _QUAD_GAUSS:
            _, detJ = self._jacobian(xi, eta)
            B = self.b_matrix(xi, eta)
            K += B.T @ self.C @ B * detJ
        return K

    # ------------------------------------------------------------------
    def area(self) -> float:
        """Element area [m^2]."""
        A = 0.0
        for xi, eta in _QUAD_GAUSS:
            _, detJ = self._jacobian(xi, eta)
            A += detJ
        return A


# --------------------------------------------------------------------------- #
# Mesh
# --------------------------------------------------------------------------- #
@dataclass
class PlaneStrainMesh:
    """Structured rectangular 2-D mesh (nx x ny quads).

    Attributes:
        nx / ny: element counts along x / y
        Lx / Ly: domain size [m]
        nodes:   (n, 2) node coordinates
        conn:    (n_elem, 4) connectivity (counter-clockwise)
        E / nu:  material
    """
    nx: int
    ny: int
    Lx: float
    Ly: float
    E: float
    nu: float

    def __post_init__(self) -> None:
        if self.nx < 1 or self.ny < 1:
            raise ValueError("nx/ny must be >= 1")
        self._build()

    def _build(self) -> None:
        nxp, nyp = self.nx + 1, self.ny + 1
        xs = np.linspace(0.0, self.Lx, nxp)
        ys = np.linspace(0.0, self.Ly, nyp)
        self.nodes = np.array([[x, y] for y in ys for x in xs], dtype=float)
        self.conn = []
        for j in range(self.ny):
            for i in range(self.nx):
                n0 = j * nxp + i
                self.conn.append([
                    n0, n0 + 1, n0 + 1 + nxp, n0 + nxp,
                ])
        self.conn = np.array(self.conn, dtype=int)
        self.n_dof = 2 * self.nodes.shape[0]
        self.n_elem = self.conn.shape[0]

    # ------------------------------------------------------------------
    def node_index(self, i: int, j: int) -> int:
        """Global node index at grid position (i, j)."""
        return j * (self.nx + 1) + i

    def element_coords(self, e: int) -> np.ndarray:
        """(4, 2) node coordinates of element ``e``."""
        return self.nodes[self.conn[e]]

    def element_stiffness(self, e: int) -> np.ndarray:
        """8x8 element stiffness."""
        return Quad2D(self.element_coords(e), self.E, self.nu).stiffness()

    def dof_map(self, e: int) -> np.ndarray:
        """Global DOF indices of element ``e`` (8)."""
        return np.repeat(self.conn[e] * 2, 2) + np.tile([0, 1], 4)


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def assemble_stiffness(mesh: PlaneStrainMesh) -> csr_matrix:
    """Assemble the global sparse stiffness matrix."""
    rows, cols, vals = [], [], []
    for e in range(mesh.n_elem):
        Ke = mesh.element_stiffness(e)
        dofs = mesh.dof_map(e)
        for a in range(8):
            for b in range(8):
                rows.append(dofs[a])
                cols.append(dofs[b])
                vals.append(Ke[a, b])
    K = coo_matrix((vals, (rows, cols)), shape=(mesh.n_dof, mesh.n_dof))
    return K.tocsr()


def winkler_foundation(
    mesh: PlaneStrainMesh,
    k_w: float,
    j_row: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Winkler springs on the node row ``j_row`` (bottom by default).

    Each node on the row carries a spring ``k = k_w * tributary_length``
    (per unit out-of-plane depth) acting on the vertical DOF.

    Returns:
        ``(dofs, stiffnesses)`` -- the vertical DOF indices and the
        diagonal spring values to add to the global stiffness.
    """
    nxp = mesh.nx + 1
    dofs = []
    k_vals = []
    for i in range(nxp):
        node = mesh.node_index(i, j_row)
        # tributary length: half the neighbour spacing at the edges
        if i == 0 or i == nxp - 1:
            trib = 0.5 * (mesh.Lx / mesh.nx)
        else:
            trib = mesh.Lx / mesh.nx
        dofs.append(2 * node + 1)  # vertical DOF
        k_vals.append(k_w * trib)
    return np.array(dofs, dtype=int), np.array(k_vals, dtype=float)
