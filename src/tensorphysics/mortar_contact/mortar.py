"""Mortar contact (Lagrange multiplier, no-penetration) for ice indentation.

Campaign node **P364W3-N01**.  Implements the *mortar* contact between a
deformable ice plate (slave) and a rigid cylindrical indenter (master):

* the contact interface ``Gamma_c`` is the top edge of the plate; the
  Lagrange multiplier ``lambda`` is the contact pressure;
* the weak-form constraint ``int_Gamma_c lambda (v_n^slave - v_n^master)``
  is discretised with the **mortar integration matrix** ``B`` (the 1-D
  mass matrix on the contact edge);
* the discrete system is the **saddle point**
  ``[K B^T; B 0] [u; lambda] = [f; -g0]``;
* the solution uses an **active-set** strategy: the contact nodes inside
  the indenter footprint are constrained (``B u = -g0``), the system is
  solved directly with a sparse mixed solver, and the active set is
  re-evaluated until no new penetrating node appears.

The penetration is measured as ``g = B u + g0`` (positive = penetrating);
the mortar solution drives ``g -> 0`` on the active set to machine
precision, while the penalty baseline (``k_p g``) keeps a finite
``O(1/k_p)`` penetration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat, hstack, vstack
from scipy.sparse.linalg import spsolve

from .fem2d import PlaneStrainMesh, assemble_stiffness, winkler_foundation

__all__ = [
    "CylindricalIndenter",
    "mortar_matrix",
    "MortarContact",
    "ActiveSetSolver",
    "UzawaSolver",
    "solve_mortar_contact",
]


# --------------------------------------------------------------------------- #
# Indenter geometry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CylindricalIndenter:
    """Rigid cylinder (2-D cross-section = circle), apex at ``(xc, yc)``.

    The cylinder surface is ``y = yc - sqrt(R^2 - (x - xc)^2)`` (the
    lowest point is at ``x = xc``).  ``yc`` is advanced downwards in a
    displacement-controlled test.
    """
    radius: float
    xc: float
    yc: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("radius must be positive")

    def advance(self, delta: float) -> "CylindricalIndenter":
        """Return a copy whose apex is ``delta`` lower."""
        return CylindricalIndenter(self.radius, self.xc, self.yc - delta)

    def surface_z(self, x: float) -> float:
        """Cylinder surface height at ``x`` [m].

        For ``|x - xc| > R`` the point is outside the cylinder footprint and
        the surface is taken at the cylinder *top* ``yc`` (no contact).
        """
        dx = x - self.xc
        r2 = self.radius ** 2 - dx * dx
        if r2 < 0:
            return self.yc  # outside the footprint: no contact
        return self.yc - np.sqrt(max(r2, 0.0))

    def gap(self, x: float, y: float) -> float:
        """Penetration gap ``g = y - y_cylinder`` (positive = penetrating)."""
        return y - self.surface_z(x)


# --------------------------------------------------------------------------- #
# Mortar matrix
# --------------------------------------------------------------------------- #
def mortar_matrix(
    mesh: PlaneStrainMesh,
    contact_nodes: np.ndarray,
) -> csr_matrix:
    """Mortar integration matrix ``B`` (n_contact x n_dof).

    ``B[i, j]`` is the integral of the contact shape function ``N_i``
    against the vertical-displacement shape function of node ``j`` over
    the contact edge (the 1-D mass matrix on the top row).  For a uniform
    mesh this is the standard ``[2/3, 1/6]`` stencil.

    ``B u`` is the *weighted average* vertical displacement of the contact
    edge -- the mortar measure of the penetration.
    """
    nxp = mesh.nx + 1
    h = mesh.Lx / mesh.nx
    n_contact = len(contact_nodes)
    rows, cols, vals = [], [], []
    for a, na in enumerate(contact_nodes):
        ia = na % nxp
        w_diag = (2.0 * h / 3.0) if (0 < ia < nxp - 1) else (h / 3.0)
        rows.append(a)
        cols.append(2 * na + 1)  # vertical DOF
        vals.append(w_diag)
        if ia < nxp - 1:
            nb = na + 1
            rows.append(a)
            cols.append(2 * nb + 1)
            vals.append(h / 6.0)
        if ia > 0:
            nb = na - 1
            rows.append(a)
            cols.append(2 * nb + 1)
            vals.append(h / 6.0)
    B = coo_matrix((vals, (rows, cols)), shape=(n_contact, mesh.n_dof))
    return B.tocsr()


# --------------------------------------------------------------------------- #
# Contact state
# --------------------------------------------------------------------------- #
@dataclass
class MortarContact:
    """Mortar contact state for one load step.

    Attributes:
        u:        displacement solution [m]
        lam:      Lagrange multipliers (contact pressures) [Pa]
        gap:      mortar penetration ``B u + g0`` [m]
        active:   active contact nodes (gap >= 0)
        P:        total contact force [N/m]
        n_iter:   active-set iterations used
        converged: True when the penetration is below the tol
    """
    u: np.ndarray
    lam: np.ndarray
    gap: np.ndarray
    active: np.ndarray
    P: float
    n_iter: int
    converged: bool


# --------------------------------------------------------------------------- #
# Active-set solver (direct saddle-point solve)
# --------------------------------------------------------------------------- #
class ActiveSetSolver:
    """Direct active-set solution of the mortar saddle-point system.

    The contact nodes with ``g0 > 0`` (inside the indenter footprint) are
    constrained by ``B u = -g0``; the mixed system
    ``[K B^T; B 0] [u; lam] = [f; -g0]`` is solved with a sparse direct
    solver.  After the solve the gap is re-checked and any newly
    penetrating node is added to the active set (a few sweeps suffice for
    a convex contact).
    """

    def __init__(
        self,
        K: csr_matrix,
        B: csr_matrix,
        tol: float = 1e-12,
        max_iter: int = 20,
    ) -> None:
        self.K = K
        self.B = B
        self.tol = tol
        self.max_iter = max_iter

    def solve(
        self,
        f: np.ndarray,
        g0: np.ndarray,
        fixed_dofs: Optional[np.ndarray] = None,
        fixed_vals: Optional[np.ndarray] = None,
    ) -> MortarContact:
        """Solve the mortar contact (active-set, direct)."""
        n = self.K.shape[0]
        n_c = self.B.shape[0]
        fixed = np.asarray(fixed_dofs, dtype=int) if fixed_dofs is not None else np.array([], dtype=int)
        vals = np.zeros(fixed.size) if fixed_vals is None else np.asarray(fixed_vals, dtype=float)
        free = np.setdiff1d(np.arange(n), fixed)

        # initial active set: nodes with a positive initial gap
        active = g0 > 0
        u = np.zeros(n)
        u[fixed] = vals
        lam = np.zeros(n_c)

        for it in range(self.max_iter):
            if not np.any(active):
                break
            # build the reduced saddle-point system on the active set
            act_idx = np.where(active)[0]
            Ba = self.B[act_idx]  # (n_active, n_dof)
            # eliminate the fixed DOFs
            Ba_free = Ba[:, free].tocsc()
            n_a = Ba_free.shape[0]
            # Kff
            Kff = self.K[free][:, free].tocsc()
            # saddle point: [Kff  Ba^T; Ba  0] [u_f; lam_a] = [rhs; -g0_a]
            # (build with vstack/hstack -- bmat drops the zero block)
            n_a = Ba_free.shape[0]
            top = hstack([Kff, Ba_free.T]).tocsc()
            bottom = hstack([Ba_free, coo_matrix((n_a, n_a)).tocsc()]).tocsc()
            K_sys = vstack([top, bottom]).tocsc()
            rhs_u = f[free] - self.K[free][:, fixed] @ vals
            rhs = np.concatenate([rhs_u, -g0[act_idx]])
            sol = spsolve(K_sys, rhs)
            u_free = sol[: len(free)]
            lam_a = sol[len(free):]
            u[free] = u_free
            lam[act_idx] = lam_a

            # re-check the gap on all contact nodes
            g = (self.B @ u) + g0
            new_active = g > self.tol
            if np.array_equal(new_active, active):
                break
            active = new_active

        g = (self.B @ u) + g0
        # active = nodes in contact (lambda > 0); the gap is ~0 there
        active = lam > 0
        P = float(np.sum(lam[active]))
        return MortarContact(
            u=u, lam=lam, gap=g, active=active, P=P,
            n_iter=it + 1,
            converged=np.max(np.abs(g[active])) < self.tol if np.any(active) else True,
        )


# --------------------------------------------------------------------------- #
# Uzawa solver (kept for the C4 cost comparison)
# --------------------------------------------------------------------------- #
class UzawaSolver:
    """Uzawa iteration for the mortar saddle-point system (reference).

    ``lambda^{k+1} = max(0, lambda^k + rho * (B u^k + g0))`` on the active
    set; ``u`` is re-solved from ``K u = f - B^T lambda`` each sweep.
    """

    def __init__(
        self,
        K: csr_matrix,
        B: csr_matrix,
        rho: float = 1e8,
        tol: float = 1e-10,
        max_iter: int = 200,
    ) -> None:
        self.K = K
        self.B = B
        self.rho = rho
        self.tol = tol
        self.max_iter = max_iter

    def solve(
        self,
        f: np.ndarray,
        g0: np.ndarray,
        fixed_dofs: Optional[np.ndarray] = None,
        fixed_vals: Optional[np.ndarray] = None,
    ) -> MortarContact:
        """Solve the mortar contact (Uzawa iteration)."""
        n = self.K.shape[0]
        n_c = self.B.shape[0]
        lam = np.zeros(n_c)
        fixed = np.asarray(fixed_dofs, dtype=int) if fixed_dofs is not None else np.array([], dtype=int)
        vals = np.zeros(fixed.size) if fixed_vals is None else np.asarray(fixed_vals, dtype=float)
        free = np.setdiff1d(np.arange(n), fixed)

        Kff = self.K[free][:, free].tocsc()
        u = np.zeros(n)
        u[fixed] = vals

        for it in range(self.max_iter):
            rhs = f[free] - (self.B.T @ lam)[free] - self.K[free][:, fixed] @ vals
            u[free] = spsolve(Kff, rhs)
            g = (self.B @ u) + g0
            active = g > 0
            if not np.any(active):
                break
            lam = np.maximum(0.0, lam + self.rho * g)
            if np.max(np.abs(g[active])) < self.tol:
                break

        g = (self.B @ u) + g0
        # active = nodes in contact (lambda > 0); the gap is ~0 there
        active = lam > 0
        P = float(np.sum(lam[active]))
        return MortarContact(
            u=u, lam=lam, gap=g, active=active, P=P,
            n_iter=it + 1,
            converged=np.max(np.abs(g[active])) < self.tol if np.any(active) else True,
        )


# --------------------------------------------------------------------------- #
# Convenience driver
# --------------------------------------------------------------------------- #
def solve_mortar_contact(
    mesh: PlaneStrainMesh,
    indenter: CylindricalIndenter,
    k_w: float,
    delta: float,
    tol: float = 1e-12,
    max_iter: int = 20,
    penalty_baseline: bool = False,
    k_p: float = 1e12,
    method: str = "active_set",
) -> MortarContact:
    """Solve one indentation step (displacement-controlled).

    Args:
        mesh: ice-plate mesh
        indenter: rigid cylinder (at the *initial* position)
        k_w: Winkler foundation modulus [N/m^3]
        delta: indenter advance [m]
        tol / max_iter: active-set solver parameters
        penalty_baseline: use the penalty contact instead of the mortar
        k_p: penalty stiffness [Pa/m]
        method: ``"active_set"`` (default) or ``"uzawa"``

    Returns:
        MortarContact with the displacement and contact state.
    """
    K = assemble_stiffness(mesh)
    w_dofs, w_vals = winkler_foundation(mesh, k_w, j_row=0)
    K = K + coo_matrix(
        (w_vals, (w_dofs, w_dofs)), shape=(mesh.n_dof, mesh.n_dof)
    ).tocsr()

    nxp = mesh.nx + 1
    top_nodes = np.array([mesh.node_index(i, mesh.ny) for i in range(nxp)])
    B = mortar_matrix(mesh, top_nodes)

    ind = indenter.advance(delta)
    g0 = np.array([ind.gap(mesh.nodes[n, 0], mesh.nodes[n, 1]) for n in top_nodes])

    fixed_dofs = []
    fixed_vals = []
    for i in range(nxp):
        n = mesh.node_index(i, 0)
        fixed_dofs.append(2 * n)
        fixed_vals.append(0.0)
    for j in range(mesh.ny + 1):
        n = mesh.node_index(0, j)
        fixed_dofs.append(2 * n)
        fixed_vals.append(0.0)
        n = mesh.node_index(mesh.nx, j)
        fixed_dofs.append(2 * n)
        fixed_vals.append(0.0)
    fixed_dofs = np.array(fixed_dofs, dtype=int)
    fixed_vals = np.array(fixed_vals, dtype=float)

    if penalty_baseline:
        # penalty: the contact force is -k_p B^T (B u + g0); the system is
        # (K + k_p B^T B) u = -k_p B^T g0  (the initial gap drives the contact)
        Kp = K + (k_p * (B.T @ B)).tocsr()
        f_pen = -k_p * (B.T @ g0)
        u = np.zeros(mesh.n_dof)
        free = np.setdiff1d(np.arange(mesh.n_dof), fixed_dofs)
        u[fixed_dofs] = fixed_vals
        rhs = f_pen[free] - Kp[free][:, fixed_dofs] @ fixed_vals
        u[free] = spsolve(Kp[free][:, free].tocsc(), rhs)
        g = (B @ u) + g0
        active = g > 0
        P = float(np.sum(k_p * g[active]))
        return MortarContact(
            u=u, lam=k_p * g, gap=g, active=active, P=P,
            n_iter=1, converged=True,
        )

    f = np.zeros(mesh.n_dof)
    if method == "uzawa":
        solver = UzawaSolver(K, B, rho=1e8, tol=tol, max_iter=max_iter)
    else:
        solver = ActiveSetSolver(K, B, tol=tol, max_iter=max_iter)
    return solver.solve(f, g0, fixed_dofs, fixed_vals)
