#!/usr/bin/env python3
"""Regression tests for the de Vahl Davis (1983) natural-convection benchmark
(TP-NATCONV-DEVAHLDAVIS, hard_dsv4).

These tests document the *diagnosed* state of the ``BoussinesqCavity``
(``benchmarks/TP-NATCONV-DEVAHLDAVIS/run.py``) after a root-cause audit:

* the base ``StaggeredFVM`` sets ``nu = lx/re``, but ``run.py`` passes
  ``re = Pr``, so the momentum diffusivity is ``nu = 1/Pr`` (1.408) instead of
  ``Pr`` (0.71) -- a factor-2 error in the de Vahl Davis diffusion term;
* ``run.py`` multiplies the buoyancy by a hardcoded ``0.744`` calibration
  (no physical basis);
* the base ``project`` subtracts ``div(f)`` from the Poisson RHS, leaving
  ``div(u) = dt*div(f)`` (a spurious mass source for a Boussinesq body force).

The corrected physics (``nu = Pr``, ``Ra*Pr*T``, standard divergence-free
projection) is the *correct* de Vahl Davis formulation, but it still over-predicts
the hot-wall mean Nusselt number (Nu ~ 3.23 vs 2.243 at Ra=1e4, ~44% error,
grid-independent).  These tests therefore record an honest FAIL -- the benchmark
is not yet met -- and pin the exact numbers so a later fix can be measured against
them.  Pure conduction (Ra=0) is included as a control: it gives Nu=1 exactly,
so the temperature discretisation is not the source of the error.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "benchmarks" / "TP-NATCONV-DEVAHLDAVIS" / "hard_dsv4"))

from diag_physics import FixedCavity, _auto_dt  # noqa: E402
from diag_proj import StdProjectCavity  # noqa: E402

DEVAHLDAVIS_REF = {1e4: 2.243, 1e5: 4.519}


def _run_to_steady(solver, t_final: float = 0.5) -> float:
    """Run a solver to (near) steady state and return the mean hot-wall Nu."""
    dt = _auto_dt(solver.h, solver.Pr)
    t = 0.0
    while t < t_final:
        solver.step(dt)
        t += dt
    return solver.nusselt()


def test_base_solver_nu_is_inverse_pr():
    """The base solver's ``nu`` is ``1/re``; ``run.py`` passes ``re=Pr``."""
    from tensorphysics.interface_conservation.fvm import StaggeredFVM
    s = StaggeredFVM(8, 8, lx=1.0, ly=1.0, re=0.71)
    assert s.nu == pytest.approx(1.0 / 0.71, rel=1e-12)
    # the de Vahl Davis momentum diffusivity is Pr, not 1/Pr
    assert s.nu != pytest.approx(0.71)


def test_baseline_reproduces_historical_fail():
    """The unmodified BoussinesqCavity reproduces the historical 18.6% error."""
    s = FixedCavity(32, 32, 1e4, 0.71, fix_nu=False, fix_buoy=False, fix_tv=False)
    nu = _run_to_steady(s, t_final=0.3)
    rel = abs(nu - DEVAHLDAVIS_REF[1e4]) / DEVAHLDAVIS_REF[1e4]
    # historical verdict: 18.6% at 64x64; 32x32 is within a couple of % of that
    assert rel > 0.03
    assert nu == pytest.approx(2.66, rel=0.05)


def test_corrected_physics_is_correct_formulation_but_still_fails():
    """nu=Pr + Ra*Pr*T + standard projection is the right de Vahl Davis form,
    yet still over-predicts Nu by ~44% (grid-independent) -- honest FAIL."""
    s = StdProjectCavity(32, 32, 1e4, 0.71)
    nu = _run_to_steady(s, t_final=0.3)
    rel = abs(nu - DEVAHLDAVIS_REF[1e4]) / DEVAHLDAVIS_REF[1e4]
    assert rel > 0.03
    assert nu == pytest.approx(3.23, rel=0.05)


def test_corrected_physics_grid_independent_error():
    """The ~44% error is not a discretisation artefact (32 vs 64 grid)."""
    nu32 = _run_to_steady(StdProjectCavity(32, 32, 1e4, 0.71), t_final=0.3)
    nu64 = _run_to_steady(StdProjectCavity(64, 64, 1e4, 0.71), t_final=0.3)
    assert abs(nu32 - nu64) / nu64 < 0.05          # grid-converged
    assert abs(nu64 - DEVAHLDAVIS_REF[1e4]) / DEVAHLDAVIS_REF[1e4] > 0.03


def test_pure_conduction_control_nu_equals_one():
    """Ra=0 (no buoyancy) must give the pure-conduction Nu=1 -- this passes,
    so the temperature advection/diffusion discretisation is correct."""
    s = StdProjectCavity(32, 32, 0.0, 0.71)
    nu = _run_to_steady(s, t_final=0.5)
    assert nu == pytest.approx(1.0, abs=1e-6)


def test_standard_projection_is_divergence_free():
    """The corrected projection must leave div(u)=0 (the base one does not)."""
    s = StdProjectCavity(32, 32, 1e4, 0.71)
    _run_to_steady(s, t_final=0.3)
    assert float(np.abs(s.divergence()).max()) < 1e-6


def test_velocity_field_too_strong_vs_de_vahl_davis():
    """Secondary diagnostic: the corrected solver's mid-plane v is ~80% above
    the de Vahl Davis v_max=19.6 (Ra=1e4) -- the circulation is over-strong."""
    s = StdProjectCavity(64, 64, 1e4, 0.71)
    _run_to_steady(s, t_final=0.3)
    v_mid = float(s.v[:, 32].max())
    # de Vahl Davis v_max at Ra=1e4 is 19.617; the solver gives ~35
    assert v_mid > 19.617 * 1.5
