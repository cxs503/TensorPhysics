"""Clamped circular plate FEM (Kirchhoff-Love theory).

Extends CircularPlateFE with clamped boundary conditions.

Physics
-------
Governing equation (axisymmetric bending):
    D * (1/r) * d/dr [ r * d/dr ( (1/r) * d/dr (r * dw/dr) ) ] = q

Boundary conditions (clamped at r = a):
    w(a) = 0,  dw/dr(a) = 0
    where M_r = -D (d^2w/dr^2 + nu/r * dw/dr)

At r = 0 (center, symmetry):
    dw/dr(0) = 0,  w finite

Analytical solution (Timoshenko & Woinowsky-Krieger, Eq. 252.3):
    w(r) = (q * a^4 / (64 * D)) * (1 - (r/a)^2)^2
    w_center = q * a^4 / (64 * D)

Element
-------
Hermite cubic in radial direction. Each element has 2 nodes, each with
2 DOFs: (w, dw/dr). 4x4 element stiffness matrix assembled from the
variational form:

    U = pi*D * integral_0^a [r*(d^2w/dr^2)^2 + 2*nu*(dw/dr)*(d^2w/dr2)
                              + (1/r)*(dw/dr)^2] dr

The second term is integrated by parts to avoid the 1/r singularity:
    integral 2*nu*(dw/dr)*(d^2w/dr^2) dr = [nu*(dw/dr)^2]_0^a

So the element stiffness is:
    Ke[i,j] = pi*D * integral_0^le [r * d2N_i/dr2 * d2N_j/dr2
                                     + (1/r) * dN_i/dr * dN_j/dr] dr
              + pi*D * nu * [dN_i/dr * dN_j/dr]_0^le

For the first element at r=0, we use a coordinate transformation
r = s^2 to handle the 1/r singularity.

Usage
-----
    from tensorphysics.plate_shell.clamped_circular_plate_fe import ClampedCircularPlateFE
    fe = ClampedCircularPlateFE(a=1.0, D=1e6, nu=0.3, n_elem=8)
    u = fe.solve(q=1e4)
    w_center = fe.center_deflection()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from tensorphysics.plate_shell.circular_plate_fe import (
    _element_stiffness_regular,
    _hermite_basis,
)

__all__ = ["ClampedCircularPlateFE", "clamped_circular_plate_analytic"]


def clamped_circular_plate_analytic(r: np.ndarray, a: float, q: float,
                                    D: float, nu: float) -> np.ndarray:
    """Analytic deflection profile for clamped circular plate.

    w(r) = (q * a^4 / (64 * D)) * (1 - (r/a)^2)^2
    """
    r = np.asarray(r, dtype=float)
    w = (q * a**4 / (64.0 * D)) * (1.0 - (r / a)**2)**2
    return w


@dataclass
class ClampedCircularPlateFE:
    """Clamped circular plate under uniform pressure (axisymmetric FEM).

    Parameters
    ----------
    a : float
        Plate radius [m].
    D : float
        Flexural rigidity [N·m].
    nu : float
        Poisson's ratio.
    n_elem : int
        Number of radial elements (default 8).
    """

    a: float
    D: float
    nu: float
    n_elem: int = 8
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def le(self) -> float:
        """Element length in radial direction."""
        return self.a / self.n_elem

    @property
    def ndof(self) -> int:
        """Total number of degrees of freedom."""
        return 2 * (self.n_elem + 1)

    def _element_nodes(self, e: int) -> Tuple[int, int]:
        """Node indices for element e."""
        return e, e + 1

    def assemble(self) -> Tuple[sp.csr_matrix, np.ndarray]:
        """Assemble global stiffness matrix and load vector.

        Returns
        -------
        K : sparse matrix
            Global stiffness matrix.
        f : ndarray
            Global load vector (for unit pressure).
        """
        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        f = np.zeros(self.ndof)

        for e in range(self.n_elem):
            n0, n1 = self._element_nodes(e)
            r0 = n0 * self.le
            r1 = n1 * self.le

            # Use fine mesh for first element to handle 1/r singularity
            if e == 0:
                Ke, fe_vec = _element_stiffness_regular(r0, r1, self.D, self.nu, n_gauss=32)
            else:
                Ke, fe_vec = _element_stiffness_regular(r0, r1, self.D, self.nu)

            dofs = [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1]

            for i in range(4):
                for j in range(4):
                    rows.append(dofs[i])
                    cols.append(dofs[j])
                    vals.append(float(Ke[i, j]))
                f[dofs[i]] += fe_vec[i]

        K = sp.coo_matrix(
            (np.array(vals), (np.array(rows), np.array(cols))),
            shape=(self.ndof, self.ndof)
        ).tocsr()

        return K, f

    def boundary_conditions(self) -> Dict[int, float]:
        """Clamped boundary conditions.

        At r = 0 (node 0): dw/dr = 0 (symmetry) -> DOF 1 = 0
        At r = a (last node): w = 0, dw/dr = 0 (clamped) -> DOFs ndof-2, ndof-1 = 0
        """
        cons: Dict[int, float] = {1: 0.0}  # dw/dr = 0 at r=0
        cons[self.ndof - 2] = 0.0  # w = 0 at r=a
        cons[self.ndof - 1] = 0.0  # dw/dr = 0 at r=a
        return cons

    def solve(self, q: float = 1.0e4) -> np.ndarray:
        """Solve the linear system for uniform pressure q.

        Parameters
        ----------
        q : float
            Uniform pressure [Pa].

        Returns
        -------
        u : ndarray
            Nodal displacement vector [w0, theta0, w1, theta1, ...].
        """
        K, f_unit = self.assemble()
        cons = self.boundary_conditions()
        fixed = np.array(sorted(cons.keys()), dtype=int)
        free = np.setdiff1d(np.arange(self.ndof), fixed)

        u = np.zeros(self.ndof)
        u[fixed] = np.array([cons[k] for k in fixed])

        Kff = K[free][:, free].tocsc()
        rhs = f_unit[free] * q - K[free][:, fixed] @ u[fixed]
        u[free] = spla.spsolve(Kff, rhs)

        self._cache["u"] = u
        self._cache["q"] = q
        self._cache["K"] = K
        self._cache["f_unit"] = f_unit
        return u

    @property
    def u(self) -> np.ndarray:
        if "u" not in self._cache:
            raise RuntimeError("call solve(q) before reading u")
        return self._cache["u"]

    def center_deflection(self) -> float:
        """Center deflection [m]."""
        if "u" not in self._cache:
            raise RuntimeError("call solve(q) before reading center_deflection")
        return float(self.u[0])

    def deflection_field(self) -> Tuple[np.ndarray, np.ndarray]:
        """Nodal deflection field for plotting.

        Returns
        -------
        r : ndarray
            Radial coordinates [m].
        w : ndarray
            Deflection values [m].
        """
        if "u" not in self._cache:
            raise RuntimeError("call solve(q) before reading deflection_field")
        r = np.linspace(0.0, self.a, self.n_elem + 1)
        w = self.u[0::2]  # Extract w DOFs
        return r, w
