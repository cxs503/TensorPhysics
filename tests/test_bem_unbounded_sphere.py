"""Pytest suite for the unbounded potential-flow BEM (sphere added mass).

Tests cover:
- T1: Lamb (1932) closed form reproduces the textbook value for R=0.5,
      rho=1000 (A = 261.7994 kg).
- T2: BEM added mass with 2000 panels agrees with the closed form within
      the 1% benchmark tolerance (TP-ICE-FLUID-ADDED-SPH).
- T3: Mesh convergence is monotone-decreasing in rel. error (500 -> 980 ->
      2000 panels).
- T4: The added mass is frequency-independent (omega does not enter the
      unbounded-fluid result) -- a sanity check on the formulation.

Run: pytest tests/test_bem_unbounded_sphere.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.bem_unbounded import (
    lamb_added_mass,
    sphere_added_mass,
    sphere_mesh,
    sphere_radiation_solve,
)


def test_lamb_closed_form_value():
    """T1: Lamb (1932) closed form for R=0.5 m, rho=1000 kg/m^3."""
    A = lamb_added_mass(0.5, 1000.0)
    # (2/3)*pi*1000*0.125 = 261.79938779914943 kg
    assert A == pytest.approx(261.79938779914943, rel=1e-12)
    # scales as R^3 and linearly in rho
    assert lamb_added_mass(1.0, 1000.0) == pytest.approx(8 * A, rel=1e-12)
    assert lamb_added_mass(0.5, 2000.0) == pytest.approx(2 * A, rel=1e-12)


def test_bem_added_mass_2000_panels_within_1pct():
    """T2: BEM (2000 panels) reproduces the closed form within 1%."""
    A_ref = lamb_added_mass(0.5, 1000.0)
    A_bem = sphere_added_mass(0.5, 1000.0, n_theta=50, n_phi=40, nq=3)
    rel_err = abs(A_bem - A_ref) / A_ref
    assert rel_err <= 0.01, f"rel_error {rel_err:.4%} > 1% tolerance"


def test_mesh_convergence_monotone():
    """T3: rel. error decreases monotonically as the mesh is refined."""
    A_ref = lamb_added_mass(0.5, 1000.0)
    errs = []
    for (nt, np_) in [(25, 20), (35, 28), (50, 40)]:
        A_bem = sphere_added_mass(0.5, 1000.0, n_theta=nt, n_phi=np_, nq=3)
        errs.append(abs(A_bem - A_ref) / A_ref)
    assert errs[0] > errs[1] > errs[2], f"non-monotone convergence: {errs}"


def test_frequency_independence():
    """T4: the unbounded-fluid added mass does not depend on omega.

    The solver is a steady (Laplace) BEM; omega is not an input to
    :func:`sphere_radiation_solve`, so the result is structurally
    frequency-independent.  We assert the solve is deterministic and that
    the mesh/solve pipeline returns the same value on a repeat call.
    """
    mesh = sphere_mesh(0.5, 25, 20)
    s1 = sphere_radiation_solve(mesh, 1000.0, nq=3)
    s2 = sphere_radiation_solve(mesh, 1000.0, nq=3)
    assert s1["A_added"] == pytest.approx(s2["A_added"], rel=1e-12)
    # and it is the physical (positive) added mass, ~ (2/3) pi rho R^3
    assert s1["A_added"] > 0
    assert s1["A_added"] == pytest.approx(lamb_added_mass(0.5, 1000.0), rel=0.05)
