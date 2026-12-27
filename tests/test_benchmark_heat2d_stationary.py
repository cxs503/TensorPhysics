"""Regression guards for the TP-HEAT2D-STATIONARY benchmark case.

The benchmark runner lives in ``benchmarks/TP-HEAT2D-STATIONARY/run.py`` (the
directory name contains dashes, hence the importlib loader).  The guards pin
the three properties that the case verification depends on:

1. the Richardson helper extrapolates in the correct direction (a same-named
   helper in the sibling benchmark TP-ICE-HEAT-2D does not, and is benign there
   only because its FD values coincide exactly on the square);
2. the reused solver ``q4_steady_conduction`` reproduces the Carslaw & Jaeger
   centre temperature of the square within the case tolerance;
3. the analytic series and the 4-fold symmetry identity agree, and the
   symmetric ("mid") corner treatment removes the centre error identically.
"""
from __future__ import annotations

import importlib.util
import os

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_PY = os.path.join(REPO, "benchmarks", "TP-HEAT2D-STATIONARY", "run.py")


def _load():
    spec = importlib.util.spec_from_file_location("tp_heat2d_stationary_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run():
    return _load()


def test_richardson_direction(run):
    """f(h) = 5 + 3 h^2 + 7 h^4 must extrapolate to 5, not away from it."""
    f = lambda h: 5.0 + 3.0 * h ** 2 + 7.0 * h ** 4
    v = run.richardson(f(1 / 64.0), 1 / 64.0, f(1 / 32.0), 1 / 32.0, p=2.0)
    assert abs(v - 5.0) < 1e-5
    # the wrong-direction variant would land near 5.0029 (the coarse value)
    assert v < f(1 / 64.0)


def test_series_matches_symmetry_identity(run):
    """Carslaw & Jaeger series at the centre equals T_hot/4 for the square."""
    val = run.series_center(1.0, 1.0, 100.0, "right", nmax=101)
    assert abs(val - 25.0) < 1e-12
    for edge in ("right", "left", "top", "bottom"):
        assert abs(run.series_center(1.0, 1.0, 100.0, edge, nmax=101) - 25.0) < 1e-12


def test_fem_center_within_case_tolerance(run):
    """Q4 FEM centre temperature on the baseline mesh is within 2 % of 25 K."""
    val, _, _, _, how = run.fem_center(20, 20, 1.0, 1.0, 100.0, 0.0, 1.0,
                                       "right", "hot")
    assert how.startswith("nodal")
    assert abs(val - 25.0) / 25.0 <= 0.02


def test_fem_second_order_convergence(run):
    """The centre error drops by ~4x per mesh halving (corner-data driven)."""
    e = []
    for n in (10, 20):
        val, _, _, _, _ = run.fem_center(n, n, 1.0, 1.0, 100.0, 0.0, 1.0,
                                         "right", "hot")
        e.append(abs(val - 25.0))
    import math
    # error ratio ~4 per halving -> observed order ~2
    assert 1.8 < math.log2(e[0] / e[1]) < 2.2


def test_symmetric_corner_treatment_is_exact(run):
    """With the averaged corner data the discrete centre value is exact."""
    val, _, _, _, _ = run.fem_center(20, 20, 1.0, 1.0, 100.0, 0.0, 1.0,
                                     "right", "mid")
    assert abs(val - 25.0) < 1e-9


def test_conductivity_invariance(run):
    """Pure Dirichlet problem: the temperature field does not depend on k."""
    a, _, _, _, _ = run.fem_center(20, 20, 1.0, 1.0, 100.0, 0.0, 0.1, "right", "hot")
    b, _, _, _, _ = run.fem_center(20, 20, 1.0, 1.0, 100.0, 0.0, 10.0, "right", "hot")
    assert abs(a - b) < 1e-9
