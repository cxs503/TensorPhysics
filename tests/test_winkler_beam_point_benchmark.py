"""Regression test for the TP-WINKLER-BEAM-POINT benchmark (m32910).

The benchmark verifies the FEM Winkler-beam solver against the Hetenyi (1946)
infinite-beam closed form at the load point ``w(0)`` and at one characteristic
length ``w(l_b)``.

R1 (m32897) FAILed: the case used a truncated free-free domain of
``L = 20 m = 2.51 l_b``, giving a *mesh-converged* 4.33% truncation error at
``w(0)`` (above the 2% tolerance).  The fix re-baselines the case to
``L = 40 m = 5.03 l_b``, where the truncation error is 0.015% — i.e. the
``'infinite beam'`` approximation is valid.  This test fails on the pre-fix
case (``L = 20 m``) and passes on the post-fix case (``L = 40 m``).

Run::

    PYTHONPATH=src python -m pytest tests/test_winkler_beam_point_benchmark.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.elastic_foundation import (
    beam_char_length,
    hetenyi_beam_point_load,
    solve_beam_foundation_fem,
)

# benchmark case parameters (TP-WINKLER-BEAM-POINT)
EI = 1.0e9          # bending stiffness [N m^2]
K = 1.0e6           # Winkler subgrade modulus [N/m^2] = [Pa/m]
P = 1000.0          # point load [N]
N_ELEM = 200        # Hermite elements (even; x=0 is a node)
TOL = 0.02          # 2% relative error on w(0)


def _w0_ref(EI, k, P):
    """Hetenyi (1946) infinite-beam centre deflection w(0) = P/(2 k l_b)."""
    lb = beam_char_length(EI, k)
    return P / (2.0 * k * lb)


def _wl_ref(EI, k, P):
    """Hetenyi (1946) closed form at x = l_b."""
    lb = beam_char_length(EI, k)
    return _w0_ref(EI, k, P) * np.exp(-1.0) * (np.cos(1.0) + np.sin(1.0))


def test_hetenyi_reference_machine_precision():
    """Reference values are the exact infinite-beam closed form (module agrees)."""
    lb = beam_char_length(EI, K)
    assert lb == pytest.approx(7.952707, rel=1e-6)
    w0 = _w0_ref(EI, K, P)
    wl = _wl_ref(EI, K, P)
    assert float(hetenyi_beam_point_load(0.0, P, EI, K)[0]) == pytest.approx(w0, rel=1e-12)
    assert float(hetenyi_beam_point_load(lb, P, EI, K)[0]) == pytest.approx(wl, rel=1e-12)


def test_case_domain_is_valid_infinite_beam_approximation():
    """Post-fix: the case domain L=40 m must be >= 5 l_b (infinite-beam validity)."""
    lb = beam_char_length(EI, K)
    L = 40.0
    assert L / lb >= 5.0, (
        "case domain must be >= 5 l_b for the 'infinite beam' approximation "
        "(R1 used L=20 m = 2.51 l_b and FAILed at 4.33%)"
    )


def test_fem_matches_hetenyi_at_case_domain():
    """Post-fix: FEM (L=40 m, n=200) matches the closed form < 2% at w(0) and w(l_b)."""
    lb = beam_char_length(EI, K)
    res = solve_beam_foundation_fem(EI, K, P, half_length=40.0, n_elem=N_ELEM)
    w0 = float(np.atleast_1d(res.evaluate(0.0))[0])
    wl = float(np.atleast_1d(res.evaluate(lb))[0])
    assert abs(w0 - _w0_ref(EI, K, P)) / _w0_ref(EI, K, P) < TOL
    assert abs(wl - _wl_ref(EI, K, P)) / _wl_ref(EI, K, P) < TOL


def test_pre_fix_domain_20m_fails_tolerance():
    """Pre-fix: L=20 m (2.51 l_b) gives a 4.33% truncation error -> above 2%.

    Documents the R1 failure mode: the error is *not* a discretisation artefact
    (it is mesh-converged) but the free-free truncation of the 'infinite' beam
    at 2.51 characteristic lengths.
    """
    lb = beam_char_length(EI, K)
    res = solve_beam_foundation_fem(EI, K, P, half_length=20.0, n_elem=N_ELEM)
    w0 = float(np.atleast_1d(res.evaluate(0.0))[0])
    err = abs(w0 - _w0_ref(EI, K, P)) / _w0_ref(EI, K, P)
    assert err > TOL
    assert err == pytest.approx(0.0433, rel=0.05)


def test_truncation_error_decays_with_domain():
    """Physical justification: error decays with L/l_b; L=5 l_b is sufficient."""
    lb = beam_char_length(EI, K)
    w0_ref = _w0_ref(EI, K, P)
    errs = []
    for L in (20.0, 30.0, 40.0, 60.0):
        res = solve_beam_foundation_fem(EI, K, P, half_length=L, n_elem=N_ELEM)
        w0 = float(np.atleast_1d(res.evaluate(0.0))[0])
        errs.append(abs(w0 - w0_ref) / w0_ref)
    # strictly decreasing with domain size
    assert all(errs[i] > errs[i + 1] for i in range(len(errs) - 1))
    # L=40 (5 l_b) < 2%; L=60 (7.5 l_b) < 1e-4
    assert errs[2] < TOL
    assert errs[3] < 1e-4
