"""Regression test: full-turn annulus seam must be coalesced (TP-TORSION-SHAFT).

Root cause of the m32244 FAIL (phi error 127 %, tau error 42 %):
``annulus_mesh`` with ``theta_span = 2*pi`` left the two seam rings
(angle 0 and angle 2*pi, which coincide physically) as *distinct* nodes.
The mesh therefore carried a free cut surface along the seam and the
"cylinder" could open up like a C, drastically under-predicting torsional
stiffness.

The fix adds ``annulus_mesh(..., closed=True)``, which coalesces the seam
ring into a single ring (a watertight cylinder).  These tests pin that
behaviour:

* a closed full-turn mesh has no duplicate node coordinates and the
  expected (reduced) node count;
* an open full-turn mesh (the legacy behaviour) still carries the seam
  duplicates, so the two are distinguishable;
* a closed cylinder is dramatically stiffer in torsion than the open one
  (the open one is the m32244 failure mode).

The physics check uses a small mesh and only asserts a wide separation
between the closed and open responses, so it stays fast.
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.solid_fem import (
    annulus_mesh,
    isotropic_elasticity,
    solve_elastic,
)


def _duplicate_count(nodes: np.ndarray) -> int:
    """Number of nodes that share coordinates with an earlier node."""
    seen: set[tuple[float, ...]] = set()
    dups = 0
    for n in nodes:
        key = tuple(np.round(n, 9))
        if key in seen:
            dups += 1
        else:
            seen.add(key)
    return dups


def test_closed_full_turn_has_no_seam_duplicates():
    """closed=True coalesces the theta=0 / theta=2*pi seam ring."""
    nr, nc, na = 6, 12, 3
    m = annulus_mesh(
        a=1e-6, b=0.05, length=1.0,
        n_radial=nr, n_circ=nc, n_axial=na,
        element="hex8", closed=True,
    )
    # No duplicate node coordinates (seam merged).
    assert _duplicate_count(m.nodes) == 0
    # Closed node count: (nr+1) * nc * (na+1)  (seam ring counted once).
    assert m.n_nodes == (nr + 1) * nc * (na + 1)
    # Open node count would be (nr+1) * (nc+1) * (na+1); they must differ.
    assert m.n_nodes < (nr + 1) * (nc + 1) * (na + 1)


def test_open_full_turn_keeps_seam_duplicates():
    """The legacy open behaviour retains the (buggy) seam duplicates."""
    nr, nc, na = 6, 12, 3
    m = annulus_mesh(
        a=1e-6, b=0.05, length=1.0,
        n_radial=nr, n_circ=nc, n_axial=na,
        element="hex8", closed=False,
    )
    # The seam ring (nr+1) nodes per z-level are duplicated.
    assert _duplicate_count(m.nodes) == (nr + 1) * (na + 1)
    assert m.n_nodes == (nr + 1) * (nc + 1) * (na + 1)


def test_closed_requires_full_turn():
    """closed=True is only meaningful for a full turn (theta_span = 2*pi)."""
    with pytest.raises(ValueError):
        annulus_mesh(
            a=1.0, b=2.0, length=1.0,
            n_radial=2, n_circ=4, n_axial=1,
            element="hex8", theta_span=np.pi / 2, closed=True,
        )


def test_closed_cylinder_torsion_stiffness():
    """A closed cylinder is far stiffer in torsion than the open (cut) one.

    The open mesh is the m32244 failure mode: its twist is ~2.3x the exact
    value (127 % error).  The closed mesh recovers the correct stiffness to
    within a few percent on a modest mesh.  We assert a wide separation so
    the test is robust to the exact mesh size.
    """
    a, L, G, nu, T = 0.05, 1.0, 79e9, 0.3, 100.0
    J = np.pi * a**4 / 2.0
    phi_exact = T * L / (G * J)
    C = isotropic_elasticity(2 * G * (1 + nu), nu)

    def twist(closed: bool) -> float:
        m = annulus_mesh(
            a=1e-6, b=a, length=L,
            n_radial=10, n_circ=12, n_axial=5,
            element="hex8", closed=closed,
        )
        tol = 1e-9 * L
        fixed = m.dofs_of_nodes(m.nodes_where(lambda x: abs(x[:, 2]) < tol))
        # End torque applied as the Saint-Venant traction, normalised so the
        # net torque about the axis is exactly T.
        f = _torque_load(m, T, L, J)
        sol = solve_elastic(m, C, fixed, loads=f, formulation="full")
        u = sol.u.reshape(-1, 3)
        fn = m.nodes_where(lambda x: abs(x[:, 2] - L) < tol)
        x, y = m.nodes[fn, 0], m.nodes[fn, 1]
        r_sq = x**2 + y**2
        mask = r_sq > 1e-12
        phi = (u[fn, 1][mask] * x[mask] - u[fn, 0][mask] * y[mask]) / (L * r_sq[mask])
        return float(np.mean(phi))

    phi_closed = twist(closed=True)
    phi_open = twist(closed=False)

    # The closed cylinder is close to the exact twist; the open one is the
    # failure mode (far too flexible).
    assert abs(phi_closed - phi_exact) / phi_exact < 0.20
    assert abs(phi_open - phi_exact) / phi_exact > 0.50
    # And the closed one is clearly stiffer (smaller twist) than the open one.
    assert phi_closed < phi_open


def _torque_load(mesh, torque, length, J):
    """Saint-Venant end traction t=(T/J)(-y,x,0), normalised to net torque T."""
    n_dof = mesh.n_dof
    f = np.zeros(n_dof)
    tol = 1e-9 * length
    face_elems = [
        e for e in range(mesh.n_elem)
        if all(mesh.nodes[n, 2] > length - tol for n in mesh.connectivity[e, 4:8])
    ]
    g = 1.0 / np.sqrt(3.0)
    pts = [(-g, -g), (g, -g), (g, g), (-g, g)]
    for e in face_elems:
        conn = mesh.connectivity[e]
        coords = mesh.element_coords(e)
        face_conn = conn[4:8]
        fc = coords[4:8]
        for (s, t) in pts:
            N = 0.25 * np.array([
                (1 - t) * (1 - s), (1 + t) * (1 - s),
                (1 + t) * (1 + s), (1 - t) * (1 + s),
            ])
            dNds = 0.25 * np.array([-(1 - t), -(1 + t), (1 + t), (1 - t)])
            dNdt = 0.25 * np.array([-(1 - s), (1 - s), (1 + s), -(1 + s)])
            Jm = np.zeros((2, 2))
            for i in range(4):
                Jm[0, 0] += dNds[i] * fc[i, 0]
                Jm[0, 1] += dNds[i] * fc[i, 1]
                Jm[1, 0] += dNdt[i] * fc[i, 0]
                Jm[1, 1] += dNdt[i] * fc[i, 1]
            detJ = abs(np.linalg.det(Jm))
            xgp = float(N @ fc[:, 0])
            ygp = float(N @ fc[:, 1])
            tvec = (torque / J) * np.array([-ygp, xgp, 0.0])
            dA = detJ
            for i in range(4):
                f[3 * face_conn[i] + np.arange(3)] += N[i] * tvec * dA
    fn = np.unique(np.concatenate([mesh.connectivity[e, 4:8] for e in face_elems]))
    fv = f[3 * fn + np.arange(3)[:, None]].T
    tq = float(np.sum(mesh.nodes[fn, 0] * fv[:, 1] - mesh.nodes[fn, 1] * fv[:, 0]))
    if abs(tq) > 1e-30:
        f *= torque / tq
    return f
