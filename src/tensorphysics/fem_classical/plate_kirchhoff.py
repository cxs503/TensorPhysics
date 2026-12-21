"""Kirchhoff simply-supported square plate solver.

Conforming bicubic Hermite (Bogner-Fox-Schmit) plate-bending finite element.

Each node carries 4 DOFs: ``(w, theta_x, theta_y, w_xy)`` with
``theta_x = d w / d y``, ``theta_y = -d w / d x`` and ``w_xy = d^2 w / dx dy``.
The element kernels (``Bb`` curvature-displacement matrix, ``Nw``
interpolation row, Gauss weights) are taken from
:mod:`tensorphysics.plate_buckling.core`; the assembly here is pure bending
(linear Kirchhoff theory, no layered plasticity and no artificial twist
stabilisation), so the linear response is a plain symmetric positive definite
solve.

Simply-supported boundary conditions (SSSS): ``w = 0`` along all four edges,
rotations free (the Kirchhoff moment condition ``M_nn = 0`` is natural).

For a simply-supported square plate under uniform pressure ``q`` the central
deflection is the Navier double Fourier series (Timoshenko &
Woinowsky-Krieger, *Theory of Plates and Shells*, 2nd ed., section 44),
provided by :func:`tensorphysics.fem_classical.analytical.navier_square_plate_center_deflection`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from tensorphysics.plate_buckling.core import (
    consistent_pressure_load,
    element_kernels,
)

__all__ = ["KirchhoffPlateSSSS"]


@dataclass(frozen=True)
class KirchhoffPlateSSSS:
    """Simply-supported square plate under uniform pressure.

    Parameters
    ----------
    a : float
        Plate side length [m] (square, so b = a).
    t : float
        Plate thickness [m].
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio.
    n_elem : int
        Number of elements per side (total mesh = n_elem x n_elem).
    """

    a: float
    t: float
    E: float
    nu: float
    n_elem: int

    # ------------------------------------------------------------ properties
    @property
    def D(self) -> float:
        """Flexural rigidity [N m]."""
        return self.E * self.t ** 3 / (12.0 * (1.0 - self.nu ** 2))

    @property
    def ex(self) -> float:
        return self.a / self.n_elem

    @property
    def ey(self) -> float:
        return self.a / self.n_elem

    @property
    def n_dof(self) -> int:
        return 4 * (self.n_elem + 1) ** 2

    # ------------------------------------------------------------- assembly
    def _bending_rigidity_matrix(self) -> np.ndarray:
        """Constitutive matrix for ``kappa = (-w,xx, -w,yy, -2 w,xy)``."""
        return self.D * np.array([
            [1.0, self.nu, 0.0],
            [self.nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - self.nu) / 2.0],
        ])

    def _element_stiffness(self) -> np.ndarray:
        """16 x 16 bicubic Hermite bending stiffness of one element."""
        kern = element_kernels(self.ex, self.ey)
        Cb = self._bending_rigidity_matrix()
        Ke = np.zeros((16, 16))
        for g in range(kern["Bb"].shape[0]):
            wgt = kern["weight"][g]
            Bb = kern["Bb"][g]
            Ke += wgt * (Bb.T @ Cb @ Bb)
        return Ke

    def _mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """Element connectivity (n_elem^2, 16) and nodal w DOF indices."""
        n = self.n_elem
        nid = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1)
        elems = []
        for j in range(n):
            for i in range(n):
                nodes = [nid[j, i], nid[j, i + 1], nid[j + 1, i + 1], nid[j + 1, i]]
                elems.append(np.concatenate([np.arange(4 * nd, 4 * nd + 4)
                                             for nd in nodes]))
        return np.array(elems, dtype=int), nid

    def _edge_w_dofs(self, nid: np.ndarray) -> np.ndarray:
        """DOF indices with w = 0 (all four edges, SSSS)."""
        n = self.n_elem
        edge_nodes = np.unique(np.concatenate([
            nid[0, :], nid[-1, :], nid[:, 0], nid[:, -1],
        ]))
        return 4 * edge_nodes

    def assemble(self) -> sp.csr_matrix:
        """Assemble the global bending stiffness matrix (sparse)."""
        Ke = self._element_stiffness()
        elems, _ = self._mesh()
        ndof = self.n_dof
        rows = np.repeat(elems, 16, axis=1).ravel()
        cols = np.tile(elems, (1, 16)).ravel()
        vals = np.tile(Ke.ravel(), elems.shape[0])
        return sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()

    def load_vector(self, q: float) -> np.ndarray:
        """Consistent nodal load vector for uniform pressure q [Pa]."""
        fe = consistent_pressure_load(self.ex, self.ey, q)
        elems, _ = self._mesh()
        F = np.zeros(self.n_dof)
        np.add.at(F, elems.ravel(), np.tile(fe, elems.shape[0]))
        return F

    # ---------------------------------------------------------------- solve
    def solve(self, q: float) -> Tuple[np.ndarray, sp.csr_matrix]:
        """Solve the linear plate problem under uniform pressure q.

        Parameters
        ----------
        q : float
            Uniform pressure [Pa] (positive downward).

        Returns
        -------
        u : ndarray
            Full displacement vector (4 DOFs per node).
        K : scipy.sparse.csr_matrix
            Assembled global bending stiffness.
        """
        K = self.assemble()
        _, nid = self._mesh()
        fixed = set(self._edge_w_dofs(nid).tolist())
        free = np.array([d for d in range(self.n_dof) if d not in fixed])
        Kff = K[free][:, free].tocsc()
        F = self.load_vector(q)
        u = np.zeros(self.n_dof)
        u[free] = spla.spsolve(Kff, F[free])
        return u, K

    def center_deflection(self, q: float) -> float:
        """Center deflection under uniform load q [m] (positive downward)."""
        u, _ = self.solve(q)
        _, nid = self._mesh()
        n = self.n_elem
        if n % 2 == 1:
            return float(u[4 * nid[n // 2, n // 2]])
        nodes = [nid[n // 2, n // 2], nid[n // 2, n // 2 + 1],
                 nid[n // 2 + 1, n // 2], nid[n // 2 + 1, n // 2 + 1]]
        return float(np.mean([u[4 * nd] for nd in nodes]))

    def deflection_field(self, q: float) -> Dict[str, np.ndarray]:
        """Nodal deflection field for plotting/verification.

        Returns
        -------
        dict
            ``xs``, ``ys`` (1-D node coordinates) and ``w`` (2-D array, shape
            ``(n_elem + 1, n_elem + 1)``).
        """
        u, _ = self.solve(q)
        _, nid = self._mesh()
        n = self.n_elem
        w = np.zeros((n + 1, n + 1))
        for j in range(n + 1):
            for i in range(n + 1):
                w[j, i] = u[4 * nid[j, i]]
        xs = np.linspace(0.0, self.a, n + 1)
        return {"xs": xs, "ys": xs.copy(), "w": w}

    def navier_reference(self, q: float, n_terms: int = 41) -> float:
        """Navier double-series exact center deflection [m]."""
        from tensorphysics.fem_classical.analytical import (
            navier_square_plate_center_deflection,
        )
        return navier_square_plate_center_deflection(
            self.a, self.t, self.E, self.nu, q, n_terms=n_terms
        )

    # ------------------------------------------------------- negative control
    def condition_number_no_bc(self, n_elem_small: int = 4) -> float:
        """Condition number of the stiffness matrix WITHOUT BCs.

        A free plate carries the three rigid-body modes ``w = const``,
        ``w = x`` and ``w = y``; the unconstrained bending stiffness is
        therefore singular (condition number set by round-off, >> 1e14).
        Uses a small mesh for the dense SVD.
        """
        plate = KirchhoffPlateSSSS(self.a, self.t, self.E, self.nu, n_elem_small)
        K = plate.assemble().toarray()
        s = np.linalg.svd(K, compute_uv=False)
        return float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
