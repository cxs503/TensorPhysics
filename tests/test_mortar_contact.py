"""Tests for the mortar contact (Lagrange multiplier, no-penetration).

Covers the campaign acceptance criteria:

* C1 -- no penetration: the mortar gap < 1e-10 m, the penalty baseline
  < 1e-6 m (with a stiff penalty);
* C2 -- load-indentation vs the Hertz closed form (reported, with the
  model-stiffness caveat);
* C3 -- convergence: the contact-pressure L2 error drops when the mesh
  is refined;
* C4 -- the active-set solver converges in a handful of sweeps;
* plus the 2-D plane-strain FEM kernel checks (stiffness, Winkler
  foundation, mortar matrix).
"""

import json
import numpy as np
import pytest

from tensorphysics.mortar_contact import (
    ActiveSetSolver,
    CylindricalIndenter,
    MortarContact,
    PlaneStrainMesh,
    Quad2D,
    UzawaSolver,
    assemble_stiffness,
    hertz_indentation,
    mortar_matrix,
    plane_strain_C,
    run_indentation_benchmark,
    simulate_indentation,
    solve_mortar_contact,
    winkler_foundation,
)


# ---------------------------------------------------------------------------
# 2-D plane-strain FEM kernel
# ---------------------------------------------------------------------------
class TestPlaneStrainKernel:
    """2-D quadrilateral element and assembly."""

    def test_plane_strain_C(self):
        """Plane-strain elasticity matrix (analytic)."""
        C = plane_strain_C(5e9, 0.3)
        # C11 = E(1-nu)/(1+nu)(1-2nu)
        expected = 5e9 * 0.7 / (1.3 * 0.4)
        assert C[0, 0] == pytest.approx(expected, rel=1e-12)
        assert C[0, 1] == pytest.approx(5e9 * 0.3 / (1.3 * 0.4), rel=1e-12)

    def test_quad_compression(self):
        """Uniform compression: correct strain and nodal forces."""
        nodes = np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
        q = Quad2D(nodes, 5e9, 0.3)
        K = q.stiffness()
        # bottom uy = 0, top uy = -1e-4
        u = np.zeros(8)
        u[5] = -1e-4
        u[7] = -1e-4
        f = K @ u
        # strain eps_yy = -1e-3, stress = C22 * eps
        C22 = plane_strain_C(5e9, 0.3)[1, 1]
        C22 = plane_strain_C(5e9, 0.3)[1, 1]
        sigma = C22 * (-1e-3)
        # each top node carries sigma * area / (2 * h)  (nodal force of a
        # uniform-stress quad: f = sigma * int dN/dy dA = sigma * A / (2h))
        assert f[5] == pytest.approx(sigma * 0.01 / (2 * 0.1), rel=1e-10)
        assert f[7] == pytest.approx(sigma * 0.01 / (2 * 0.1), rel=1e-10)

    def test_mesh_stiffness(self):
        """Assembled stiffness is symmetric; positive-definite with the
        Winkler foundation (the bare plate has a vertical rigid-body mode)."""
        mesh = PlaneStrainMesh(4, 2, 1.0, 0.5, 5e9, 0.3)
        K = assemble_stiffness(mesh)
        assert K.shape == (mesh.n_dof, mesh.n_dof)
        Kd = K.toarray()
        assert np.allclose(Kd, Kd.T, atol=1e-6)
        # add the Winkler foundation and the boundary constraints
        # (bottom ux = 0, side ux = 0) -> positive definite
        from scipy.sparse import coo_matrix
        dofs, vals = winkler_foundation(mesh, 1e6, j_row=0)
        Kw = K + coo_matrix((vals, (dofs, dofs)), shape=(mesh.n_dof, mesh.n_dof)).tocsr()
        fixed = []
        for i in range(mesh.nx + 1):
            fixed.append(2 * mesh.node_index(i, 0))
        for j in range(mesh.ny + 1):
            fixed.append(2 * mesh.node_index(0, j))
            fixed.append(2 * mesh.node_index(mesh.nx, j))
        free = np.setdiff1d(np.arange(mesh.n_dof), fixed)
        Kff = Kw[free][:, free].toarray()
        assert np.all(np.linalg.eigvalsh(Kff) > 0)

    def test_winkler(self):
        """Winkler springs on the bottom row."""
        mesh = PlaneStrainMesh(4, 2, 1.0, 0.5, 5e9, 0.3)
        dofs, vals = winkler_foundation(mesh, 1e6, j_row=0)
        assert len(dofs) == 5  # 5 bottom nodes
        # interior nodes: k = k_w * h_e = 1e6 * 0.25
        assert vals[1] == pytest.approx(1e6 * 0.25, rel=1e-12)


# ---------------------------------------------------------------------------
# Mortar matrix
# ---------------------------------------------------------------------------
class TestMortarMatrix:
    """Mortar integration matrix (1-D mass stencil)."""

    def test_shape(self):
        """B is (n_contact, n_dof)."""
        mesh = PlaneStrainMesh(4, 2, 1.0, 0.5, 5e9, 0.3)
        nxp = mesh.nx + 1
        top = np.array([mesh.node_index(i, mesh.ny) for i in range(nxp)])
        B = mortar_matrix(mesh, top)
        assert B.shape == (5, mesh.n_dof)

    def test_diagonal(self):
        """Interior diagonal = 2h/3, edge = h/3."""
        mesh = PlaneStrainMesh(4, 2, 1.0, 0.5, 5e9, 0.3)
        nxp = mesh.nx + 1
        top = np.array([mesh.node_index(i, mesh.ny) for i in range(nxp)])
        B = mortar_matrix(mesh, top)
        h = 1.0 / 4
        # interior node (index 2): 2h/3
        assert B[2, 2 * top[2] + 1] == pytest.approx(2 * h / 3, rel=1e-12)
        # edge node (index 0): h/3
        assert B[0, 2 * top[0] + 1] == pytest.approx(h / 3, rel=1e-12)


# ---------------------------------------------------------------------------
# Mortar contact
# ---------------------------------------------------------------------------
class TestMortarContact:
    """No-penetration contact (C1)."""

    def test_no_penetration(self):
        """The mortar gap is < 1e-10 m on the active set."""
        mesh = PlaneStrainMesh(20, 5, 4.0, 0.5, 5e9, 0.3)
        ind = CylindricalIndenter(0.1, 2.0, 0.5 + 0.1)
        sol = solve_mortar_contact(mesh, ind, 1e6, 1e-4)
        assert sol.converged
        if np.any(sol.active):
            assert np.max(np.abs(sol.gap[sol.active])) < 1e-10

    def test_penalty_baseline(self):
        """The penalty baseline has a finite (small) penetration."""
        mesh = PlaneStrainMesh(20, 5, 4.0, 0.5, 5e9, 0.3)
        ind = CylindricalIndenter(0.1, 2.0, 0.5 + 0.1)
        sol = solve_mortar_contact(
            mesh, ind, 1e6, 1e-4, penalty_baseline=True, k_p=1e17,
        )
        if np.any(sol.active):
            assert np.max(np.abs(sol.gap[sol.active])) < 1e-6

    def test_active_set_few_iterations(self):
        """C4: the active-set solver converges in < 20 sweeps."""
        mesh = PlaneStrainMesh(20, 5, 4.0, 0.5, 5e9, 0.3)
        ind = CylindricalIndenter(0.1, 2.0, 0.5 + 0.1)
        sol = solve_mortar_contact(mesh, ind, 1e6, 1e-4)
        assert sol.n_iter < 20

    def test_contact_force_positive(self):
        """The contact force is positive (the indenter is resisted)."""
        mesh = PlaneStrainMesh(20, 5, 4.0, 0.5, 5e9, 0.3)
        ind = CylindricalIndenter(0.1, 2.0, 0.5 + 0.1)
        sol = solve_mortar_contact(mesh, ind, 1e6, 1e-4)
        assert sol.P > 0


# ---------------------------------------------------------------------------
# Hertz reference
# ---------------------------------------------------------------------------
class TestHertz:
    """Hertz closed-form reference."""

    def test_formula(self):
        """delta = (P R / (E* sqrt(R)))^(2/3)."""
        E_star = 5e9 / (1 - 0.3 ** 2)
        d = hertz_indentation(50e3, 0.1, 5e9, 0.3)
        expected = (50e3 * 0.1 / (E_star * np.sqrt(0.1))) ** (2 / 3)
        assert d == pytest.approx(expected, rel=1e-12)

    def test_units(self):
        """The indentation is in metres (small for 50 kN)."""
        d = hertz_indentation(50e3, 0.1, 5e9, 0.3)
        assert 1e-4 < d < 1e-3


# ---------------------------------------------------------------------------
# Indentation benchmark
# ---------------------------------------------------------------------------
class TestIndentationBenchmark:
    """Full indentation benchmark (C1, C3, C4)."""

    def test_c1_c3_c4(self):
        """C1 (no-penetration), C3 (convergence), C4 (iterations) pass."""
        res = run_indentation_benchmark(nx=20, ny=5, n_steps=8)
        assert res["C1_no_penetration"]
        assert res["C3_convergence"]
        assert res["C4_uzawa"]

    def test_report_json(self, tmp_path):
        """The benchmark report serialises to JSON."""
        res = run_indentation_benchmark(nx=20, ny=5, n_steps=8)
        import json as _json
        s = _json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)})
        assert "C1_no_penetration" in s


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
