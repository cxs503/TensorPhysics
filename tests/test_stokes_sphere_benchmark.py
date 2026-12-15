"""Regression tests for the TP-STOKES-SPHERE benchmark (Stokes flow past a
sphere, FEM drag vs Stokes' law F_d = 6 pi mu U a).

The benchmark maps the incompressible Stokes problem onto the ``solid_fem``
kernel (shear modulus ``G = mu``, ``nu -> 0.5``) on a spherical-shell mesh.
The R2 fix had three parts, each covered here:

* a *geometric radial grading* of the spherical mesh (``radial_ratio``) so the
  first layer hugs the sphere instead of spanning ~12 sphere radii;
* a *vectorised SRI assembly* (``fast_assembly``) that is verified against the
  reference kernel to machine precision;
* a *large enough domain* (``L = 2.0``) that the spherical-container wall
  correction ``2.104 (a/L)`` is small, so a converged FEM lands within the 2 %
  tolerance of the unbounded Stokes law.

The end-to-end drag test uses a moderate mesh so it stays a unit test; the
full-resolution run is ``benchmarks/TP-STOKES-SPHERE/run.py``.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

_BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "TP-STOKES-SPHERE"
_PACKAGE = "_tensorphysics_benchmark_stokes_sphere"


def _benchmark_module(name):
    # Bind this directory as a uniquely named package, not a global run.py.
    # Keep other benchmarks' cached modules and sys.path untouched.
    if _PACKAGE not in sys.modules:
        spec = importlib.machinery.ModuleSpec(_PACKAGE, loader=None, is_package=True)
        spec.submodule_search_locations = [str(_BENCH)]
        sys.modules[_PACKAGE] = importlib.util.module_from_spec(spec)
    return importlib.import_module(f"{_PACKAGE}.{name}")


def test_benchmark_import_isolated_from_other_runs(monkeypatch):
    names = ("run", "fast_assembly", "fast_shape", "stokes_reference")
    unrelated = {name: ModuleType(name) for name in names}
    for name, module in unrelated.items():
        monkeypatch.setitem(sys.modules, name, module)
    before = sys.path[:]
    run = _benchmark_module("run")
    assert Path(run.__file__).resolve() == _BENCH / "run.py"
    assert callable(run.solve_drag)
    assert run.stokes_container_factor(0.01, 2.0) > 1
    assert all(sys.modules[name] is module for name, module in unrelated.items())
    assert sys.path == before


def _material(mu=1.0, nu=0.4999):
    from tensorphysics.solid_fem.material import isotropic_elasticity

    E = 2.0 * mu * (1.0 + nu)
    return isotropic_elasticity(E, nu)


def test_fast_assembly_matches_reference():
    """The vectorised SRI assembly must equal the reference kernel."""
    from tensorphysics.solid_fem.spherical_mesh import spherical_shell_mesh
    verify_against_reference = _benchmark_module("fast_assembly").verify_against_reference

    mesh = spherical_shell_mesh(0.01, 0.1, 4, 8, 16, radial_ratio=1.0)
    diff = verify_against_reference(mesh, _material())
    assert diff < 1e-10, f"fast vs reference SRI assembly differ: {diff:.3e}"


def test_geometric_radial_grading():
    """The graded mesh must hug the sphere: first layer << uniform layer."""
    from tensorphysics.solid_fem.spherical_mesh import spherical_shell_mesh

    a, L, n = 0.01, 2.0, 16
    graded = spherical_shell_mesh(a, L, n, 8, 16, radial_ratio=1.0)
    uniform = spherical_shell_mesh(a, L, n, 8, 16, radial_ratio=None)

    # radial node radii (unique, sorted)
    def radii(mesh):
        r = np.linalg.norm(mesh.nodes, axis=1)
        return np.unique(np.round(r, 12))

    rg, ru = radii(graded), radii(uniform)
    assert rg[0] == pytest.approx(a) and rg[-1] == pytest.approx(L)
    # first graded layer must be much thinner than the first uniform layer
    first_graded = rg[1] - rg[0]
    first_uniform = ru[1] - ru[0]
    assert first_graded < 0.5 * first_uniform
    # geometric grading: constant ratio between consecutive radii
    ratios = rg[1:] / rg[:-1]
    assert np.allclose(ratios, ratios[0], rtol=1e-9)


def test_container_factor_limits():
    """The no-slip cavity drag factor -> 1 as a/L -> 0."""
    stokes_container_factor = _benchmark_module("run").stokes_container_factor

    # Unbounded limit, and independently published mobility (Keh & Chou
    # 2004, Eq. 18) inverted to obtain drag.
    assert stokes_container_factor(0.01, 1000.0) == pytest.approx(1.0, abs=1e-4)
    x = 0.005
    mobility = (1 - 9*x/4 + 5*x**3/2 - 9*x**5/4 + x**6) / (1-x**5)
    assert stokes_container_factor(0.01, 2.0) == pytest.approx(1/mobility, rel=1e-12)


def test_fem_drag_within_tolerance():
    """End-to-end: moderate-mesh FEM drag remains within the existing 8 %
    regression bound of the unbounded Stokes law.  (Before the R2 fix the uniform mesh on a
    small domain was ~50 % high.)"""
    solve_drag = _benchmark_module("run").solve_drag

    a, U, mu, L = 0.01, 0.01, 1.0, 2.0
    r = solve_drag(a, U, mu, L, n_radial=16, n_theta=16, n_phi=32)
    # converged-trend bound: the n_radial=16 point sits ~5.3 % above the
    # unbounded reference; assert it is far below the legacy ~50 % error and
    # on the correct (over) side, i.e. the discretisation is converging to the
    # container solution from above.
    assert r["err_vs_ref"] < 0.08, f"drag error too large: {r['err_vs_ref']:.3%}"
    assert r["F_drag"] > r["F_container_exact"], (
        "FEM drag should approach the container solution from above"
    )


def test_fem_drag_converges_to_container():
    """Refining the radial direction must drive the drag toward the exact
    container solution (the discretisation error must shrink)."""
    solve_drag = _benchmark_module("run").solve_drag

    a, U, mu, L = 0.01, 0.01, 1.0, 2.0
    coarse = solve_drag(a, U, mu, L, n_radial=12, n_theta=16, n_phi=32)
    fine = solve_drag(a, U, mu, L, n_radial=20, n_theta=16, n_phi=32)
    assert fine["err_vs_container"] < coarse["err_vs_container"], (
        f"radial refinement did not reduce the container error "
        f"({coarse['err_vs_container']:.3%} -> {fine['err_vs_container']:.3%})"
    )
