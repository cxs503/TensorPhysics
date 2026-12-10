"""Regression tests for the Sneddon flat-punch benchmark (TP-SNEDDON-PUNCH).

Round-1 (m31153) FAILED because the benchmark driver (a) used the finite-block
FEM result as the *primary* value of the analytic quantity
``sneddon_flat_punch_force`` and (b) misaligned ``fixed_dofs`` with
``fixed_values`` after ``np.unique`` -- the punch was never displaced, so the
FEM force came out at ~0.4 % of the analytic value.

These tests pin the two fixes:

* the analytic closed form ``P = 2 E* a delta`` is machine-exact;
* the quarter-block FEM cross-check (:func:`flat_punch_fem_crosscheck`)
  applies the prescribed punch displacement ``u_z = -delta`` and reproduces
  the Sneddon force to a physically meaningful accuracy (the residual error is
  the finite-domain + edge-singularity discretisation of the half-space).
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.ice_indentation.analytics import (
    reduced_modulus,
    sneddon_flat_punch_force,
)
from tensorphysics.ice_indentation.verification import flat_punch_fem_crosscheck

E = 1.0e9
NU = 0.3
A = 0.1
DELTA = 0.001


def test_sneddon_flat_punch_force_matches_reference():
    """``P = 2 E* a delta`` -- machine-exact for the benchmark parameters."""
    F = sneddon_flat_punch_force(E, NU, A, DELTA)
    E_star = reduced_modulus(E, NU)
    # E* = E/(1-nu^2) = 1e9/0.91 = 1.098901e9 Pa; F = 2*E**a*delta
    assert E_star == pytest.approx(1.098901098901099e9, rel=1e-12)
    assert F == pytest.approx(2 * E_star * A * DELTA, rel=1e-12)
    assert F == pytest.approx(219780.2197802198, rel=1e-12)


def test_sneddon_flat_punch_fem_prescribed_displacement():
    """The punch-face nodes must carry ``u_z = -delta``.

    Regression: the round-1 driver called ``np.unique(fixed_dofs)`` without
    reordering ``fixed_values``, so the prescribed punch displacement landed on
    the wrong dofs and the punch was never displaced (``u_z = 0`` on the face,
    FEM force ~0.4 % of the analytic value).
    """
    r = flat_punch_fem_crosscheck(E, NU, A, DELTA, dims=(12, 12, 4))
    assert r["n_punch_nodes"] >= 9
    # every punch-face node must carry the full prescribed penetration
    assert np.allclose(r["punch_u_z"], -DELTA, rtol=0.0, atol=1e-12)


def test_sneddon_flat_punch_fem_crosscheck_ballpark():
    """The corrected FEM cross-check is in the right ballpark.

    The coarse 12x12x4 mesh resolves ~9 punch-face nodes; the error is
    dominated by the finite-domain + edge-singularity discretisation, so the
    force must sit within 15 % of the analytic value (not ~0.4 % as in the
    broken round-1 setup).
    """
    r = flat_punch_fem_crosscheck(E, NU, A, DELTA, dims=(12, 12, 4))
    F_ref = sneddon_flat_punch_force(E, NU, A, DELTA)
    assert abs(r["force_N"] - F_ref) / F_ref < 0.15
    # the symmetry-expanded total is larger than the raw quarter-block sum
    # (interior nodes carry multiplicity 4, edge 2, corner 1)
    assert r["force_quarter_N"] < r["force_N"]


def test_sneddon_flat_punch_fem_crosscheck_converges_with_refinement():
    """The FEM cross-check converges towards the analytic value as the mesh
    is refined (20x20x6 resolves the edge singularity to < 2 %)."""
    r = flat_punch_fem_crosscheck(E, NU, A, DELTA, dims=(20, 20, 6))
    F_ref = sneddon_flat_punch_force(E, NU, A, DELTA)
    assert abs(r["force_N"] - F_ref) / F_ref < 0.02
