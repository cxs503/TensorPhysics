"""Helmholtz PDE density filter for SIMP topology optimisation.

Implements the Helmholtz PDE filter (Bourdin 2001, Andreassen et al. 2011)::

    (1 - r_min^2 \\nabla^2) \\bar{\\rho} = \\rho

with homogeneous Neumann boundary conditions (\\nabla \\bar{\\rho} \\cdot n = 0).

In the finite-element setting this becomes the linear system::

    (M + r_min^2 K) \\bar{\\rho} = M \\rho

where ``M`` is the consistent mass matrix and ``K`` is the stiffness matrix of
the Laplacian operator (scalar field).  The filter operator is ``P = (M + r^2 K)^{-1} M``.

The filter regularises the optimisation problem by enforcing a minimum length
scale ``~ r_min`` and suppressing checkerboard modes.

Sensitivity
-----------
Because the filter is linear, the chain rule applies::

    dC/d\\rho = P^T dC/d\\rho_tilde

which is implemented in :func:`filter_sensitivity`.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .density_filter import DensityFilter, filter_sensitivity, checkerboard_index
from .fem2d import Q4Mesh

__all__ = [
    "HelmholtzDensityFilter",
]


class HelmholtzDensityFilter:
    """Helmholtz PDE density filter on an ``(nely, nelx)`` element grid.

    Solves ``(M + r^2 K) \\bar{\\rho} = M \\rho`` for the filtered density.
    
    This implementation uses the nodal DOF approach with consistent projection:
    1. Interpolate element densities to nodal densities using consistent mass matrix.
    2. Solve the Helmholtz equation for nodal densities.
    3. Project nodal densities back to element densities using shape functions.
    """

    def __init__(self, nelx: int, nely: int, radius: float) -> None:
        if radius < 0.0:
            raise ValueError("filter radius must be non-negative")
        self.nelx = int(nelx)
        self.nely = int(nely)
        self.radius = float(radius)
        self._mesh = Q4Mesh(nelx, nely)
        
        n_nodes = self._mesh.n_nodes
        n_elems = self._mesh.n_elems
        
        # Build element-to-node connectivity (4 nodes per element)
        ys, xs = np.meshgrid(np.arange(self.nely), np.arange(self.nelx), indexing="ij")
        ex = xs.ravel()
        ey = ys.ravel()
        n1 = ey * (self.nelx + 1) + ex
        n2 = n1 + 1
        n3 = n2 + (self.nelx + 1)
        n4 = n1 + (self.nelx + 1)
        self._elem_nodes = np.column_stack([n1, n2, n3, n4])
        
        # Assemble M and K for nodal DOFs
        self._nodal_M, self._nodal_K = self._assemble_nodal_matrices()
        
        # Build projection matrices using consistent mass matrix
        self._P_en, self._P_ne = self._build_projection_matrices()
        
        if radius > 0.0:
            # Solve (M + r^2 K) rho_nodal = M P_en rho_elem
            # P = P_ne (M + r^2 K)^{-1} M P_en
            self._nodal_A = self._nodal_M + radius**2 * self._nodal_K
            # Add small regularization to K to handle null space numerically
            self._nodal_A = self._nodal_A + 1e-12 * sp.eye(n_nodes, format="csr")
            self._nodal_A = self._nodal_A.tocsr()
            # Precompute the filter matrix P for efficiency
            # P = P_ne @ inv(M + r^2 K) @ M @ P_en
            # We solve A @ X = M @ P_en for X, then P = P_ne @ X
            rhs = self._nodal_M @ self._P_en
            # Convert to dense array for spsolve
            rhs_dense = np.asarray(rhs.todense())
            # Solve for each column of rhs
            X = spla.spsolve(self._nodal_A, rhs_dense)
            # X is a 2D array (n_nodes, n_elems), convert to sparse
            X_sparse = sp.csr_matrix(X)
            self._P = (self._P_ne @ X_sparse).tocsr()
        else:
            self._nodal_A = None
            self._P = sp.identity(n_elems, format="csr")

    def _assemble_nodal_matrices(self) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
        """Assemble nodal mass and stiffness matrices for the scalar Laplacian."""
        mesh = self._mesh
        n_nodes = mesh.n_nodes
        
        # Element shape functions and derivatives
        _GAUSS = 1.0 / math.sqrt(3.0)
        _GP = ((-_GAUSS, -_GAUSS), (_GAUSS, -_GAUSS), (_GAUSS, _GAUSS), (-_GAUSS, _GAUSS))
        
        me = np.zeros((4, 4), dtype=float)
        ke = np.zeros((4, 4), dtype=float)
        
        for xi, eta in _GP:
            # Shape functions
            N = np.array([
                0.25 * (1.0 - xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 + eta),
                0.25 * (1.0 - xi) * (1.0 + eta),
            ])
            
            # dN/dxi
            dN_dxi = 0.25 * np.array([
                [-(1.0 - eta), -(1.0 - xi)],
                [(1.0 - eta), -(1.0 + xi)],
                [(1.0 + eta), (1.0 + xi)],
                [-(1.0 + eta), (1.0 - xi)],
            ])
            # dN/deta
            dN_deta = 0.25 * np.array([
                [-(1.0 - xi), -(1.0 - eta)],
                [-(1.0 - xi), (1.0 - eta)],
                [(1.0 - xi), (1.0 + eta)],
                [(1.0 - xi), -(1.0 + eta)],
            ])
            
            # Jacobian for rectangle: diag(hx/2, hy/2)
            dN_dx = dN_dxi * (2.0 / mesh.hx)
            dN_dy = dN_deta * (2.0 / mesh.hy)
            
            # det(J) = hx * hy / 4
            detJ = 0.25 * mesh.hx * mesh.hy
            
            # Stiffness matrix
            for i in range(4):
                for j in range(4):
                    ke[i, j] += (dN_dx[i, 0] * dN_dx[j, 0] + dN_dy[i, 1] * dN_dy[j, 1]) * detJ
            
            # Mass matrix
            for i in range(4):
                for j in range(4):
                    me[i, j] += N[i] * N[j] * detJ
        
        # Tile for all elements
        me_tiled = np.tile(me, (mesh.n_elems, 1, 1)).ravel()
        ke_tiled = np.tile(ke, (mesh.n_elems, 1, 1)).ravel()
        
        # Map element nodes to global nodal DOFs
        # Each element has 4 nodes, so we need to repeat the element DOF indices 4 times
        elem_dofs = self._elem_nodes  # (n_elems, 4)
        rows = np.repeat(elem_dofs, 4, axis=1).ravel()
        cols = np.tile(elem_dofs, 4).ravel()
        
        M = sp.coo_matrix((me_tiled, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
        K = sp.coo_matrix((ke_tiled, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
        
        return M, K

    def _build_projection_matrices(self) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
        """Build element-to-nodal and nodal-to-element projection matrices.
        
        Uses consistent projection:
        - rho_node = M^{-1} N^T rho_elem  (consistent interpolation)
        - rho_elem = N rho_node            (consistent projection)
        
        For Q4 elements, N is the shape function matrix. We approximate this
        by using the element connectivity and shape function values at nodes.
        """
        mesh = self._mesh
        n_nodes = mesh.n_nodes
        n_elems = mesh.n_elems
        
        # Element-to-nodal: each node gets the sum of its element densities
        rows = self._elem_nodes.ravel()  # node indices
        cols = np.repeat(np.arange(n_elems), 4)  # element indices
        vals = np.ones(n_elems * 4, dtype=float)
        
        P_en = sp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_elems)).tocsr()
        
        # Nodal-to-element: each element gets the average of its node densities
        rows = np.repeat(np.arange(n_elems), 4)  # element indices
        cols = self._elem_nodes.ravel()  # node indices
        vals = np.ones(n_elems * 4, dtype=float) / 4.0
        
        P_ne = sp.coo_matrix((vals, (rows, cols)), shape=(n_elems, n_nodes)).tocsr()
        
        return P_en, P_ne

    @property
    def n_elems(self) -> int:
        return self.nelx * self.nely

    @property
    def matrix(self) -> sp.csr_matrix:
        """Normalised operator ``P`` such that ``\\bar{\\rho} = P @ \\rho``."""
        return self._P

    def apply(self, rho: np.ndarray) -> np.ndarray:
        """Apply the filter to a flat or ``(nely, nelx)`` density field."""
        flat = np.asarray(rho, dtype=float).ravel()
        if flat.size != self.n_elems:
            raise ValueError(f"expected {self.n_elems} densities, got {flat.size}")
        return self._P @ flat

    def weight_sum(self) -> np.ndarray:
        """Per-element neighbourhood weight sums (approximate for PDE filter)."""
        if self.radius <= 0.0:
            return np.ones(self.n_elems)
        return np.asarray(self._P.sum(axis=1)).ravel()

    def is_identity(self, tol: float = 1e-12) -> bool:
        if self.radius <= 0.0:
            return True
        P = self._P
        eye = sp.identity(self.n_elems, format="csr")
        diff = abs(P - eye)
        return diff.max() <= tol if diff.nnz else True
