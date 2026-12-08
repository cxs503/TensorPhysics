"""Regression test for the TP-MODAL-FREEFREE free-free beam modal benchmark.

The benchmark case (benchmarks/TP-MODAL-FREEFREE/run.py) verifies the first
four natural frequencies of a uniform free-free Euler-Bernoulli beam
(ice-class hull-girder idealisation) against the closed-form frequencies
derived from the classical frequency equation cos(beta_n L) cosh(beta_n L) = 1
(Timoshenko & Young, 4th ed., Table 2).  This test pins three properties of
the solver:

1. the closed-form frequency formula reproduces the classical beta_n L roots
   for the task parameters;
2. the FEM Hermite-beam eigensolver (ARPACK shift-invert) reproduces the
   closed-form frequencies within the task tolerance (1 % relative on
   natural frequencies [Hz]) and returns exactly ``n_modes`` positive
   flexible frequencies (the two rigid-body modes of the free-free beam are
   filtered out);
3. the error is discretisation error: it shrinks when the mesh is refined
   (a boundary-condition or unit error would not shrink with h).
"""

import importlib.util
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_PY = REPO_ROOT / "benchmarks" / "TP-MODAL-FREEFREE" / "run.py"

# Task parameters (benchmarks/TP-MODAL-FREEFREE/case.json)
L = 150.0
EI = 1e12
M_PRIME = 50000.0
N_MODES = 4
REL_TOL = 0.01


@pytest.fixture(scope="module")
def bench():
    assert RUN_PY.exists(), "benchmarks/TP-MODAL-FREEFREE/run.py is missing (pre-fix state)"
    spec = importlib.util.spec_from_file_location("tp_modal_freefree_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_analytical_formula_matches_classical_roots(bench):
    """f_n = (beta_n L)^2/(2 pi L^2) * sqrt(EI/m') must reproduce the
    closed-form frequencies from the tabulated beta_n L roots."""
    freqs = bench.analytical_frequencies(L, EI, M_PRIME, N_MODES)
    scale = math.sqrt(EI / M_PRIME) / (2.0 * math.pi * L**2)
    for n, beta_l in enumerate(bench.FREE_FREE_BETA_L[:N_MODES]):
        expected = beta_l**2 * scale
        assert freqs[n] == pytest.approx(expected, rel=1e-12)
    # Sanity: frequencies strictly increase with mode number.
    assert all(b > a for a, b in zip(freqs, freqs[1:]))


def test_fem_solver_within_tolerance_and_filters_rigid_body_modes(bench):
    """The numerical eigensolver must hit the closed-form frequencies within
    1 % and return exactly n_modes positive flexible frequencies."""
    fem = bench.solve_fem_frequencies(L, EI, M_PRIME, N_MODES, n_elements=200)
    ana = bench.analytical_frequencies(L, EI, M_PRIME, N_MODES)

    assert len(fem) == N_MODES
    assert all(f > 0.0 for f in fem), "rigid-body modes (f ~ 0) must be filtered out"

    for f_num, f_ref in zip(fem, ana):
        rel_err = abs(f_num - f_ref) / abs(f_ref)
        assert rel_err <= REL_TOL, (
            f"mode frequency {f_num:.6f} Hz deviates {rel_err:.3e} "
            f"from reference {f_ref:.6f} Hz (tol {REL_TOL})"
        )


def test_error_shrinks_with_mesh_refinement(bench):
    """Convergence: max relative error over the 4 flexible modes must be
    smaller on the refined mesh (200 elements) than on the coarse one
    (50 elements) -- evidence the residual error is discretisation error."""
    ana = bench.analytical_frequencies(L, EI, M_PRIME, N_MODES)

    def max_err(n_elements):
        fem = bench.solve_fem_frequencies(L, EI, M_PRIME, N_MODES, n_elements=n_elements)
        return max(abs(f - a) / abs(a) for f, a in zip(fem, ana))

    err_coarse = max_err(50)
    err_fine = max_err(200)
    assert err_fine < err_coarse, (
        f"error did not shrink with refinement: coarse={err_coarse:.3e}, fine={err_fine:.3e}"
    )
