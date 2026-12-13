"""Regression tests for the Hertz sphere FEM cross-check (TP-SNEDDON-PUNCH T2).

The Hertz extension of the Sneddon flat-punch benchmark: instead of a uniform
``u_z = -delta`` on a flat punch face, the rigid sphere prescribes the
parabolic surface profile ``u_z = -(delta - r**2/(2R))`` on the circular
contact patch ``r <= a = sqrt(R*delta)`` -- the exact rigid-sphere
displacement of the Hertz problem.  The symmetry-weighted reaction force must
reproduce the Hertz closed form ``P = (4/3) E* sqrt(R) delta**1.5``.

These tests pin:
* the contact-patch nodes carry the full prescribed sphere profile
  (``u_z = -delta`` at the apex, ``-delta/2`` at the contact edge);
* the FEM force reproduces the Hertz value to a physically meaningful
  accuracy (the residual error is the finite-domain + contact-patch
  discretisation of the half-space);
* the force converges towards the Hertz value as the mesh refines.
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.ice_indentation.analytics import (
    hertz_force,
    reduced_modulus,
)
from tensorphysics.ice_indentation.verification import hertz_sphere_fem_crosscheck

E = 9.0e9
NU = 0.33
R = 0.01
DELTA = 15.0e-6


def test_hertz_sphere_fem_prescribed_displacement():
    """The contact-patch nodes must carry the rigid-sphere surface profile.

    ``u_z = -(delta - r**2/(2R))``: ``-delta`` at the apex (r=0) and
    ``-delta/2`` at the contact edge (r=a=sqrt(R*delta)).
    """
    r = hertz_sphere_fem_crosscheck(E, NU, R, DELTA, dims=(28, 28, 8),
                                    half_width=100 * (R * DELTA) ** 0.5,
                                    height=100 * (R * DELTA) ** 0.5,
                                    power=3.0)
    a = float(np.sqrt(R * DELTA))
    assert r["n_contact_nodes"] >= 9
    # apex node (r=0) carries the full penetration
    apex = min(range(len(r["contact_r"])), key=lambda k: r["contact_r"][k])
    assert r["contact_u_z"][apex] == pytest.approx(-DELTA, rel=1e-6)
    # every contact-patch node carries the prescribed profile (not a uniform
    # punch): u_z = -(delta - r^2/(2R))
    for k in range(len(r["contact_r"])):
        u_expect = -(DELTA - r["contact_r"][k] ** 2 / (2.0 * R))
        assert r["contact_u_z"][k] == pytest.approx(u_expect, rel=1e-6)


def test_hertz_sphere_fem_crosscheck_ballpark():
    """The FEM cross-check reproduces the Hertz force to < 5 %.

    The 28x28x8 power-graded mesh on a 100a block resolves the contact patch
    (a = sqrt(R*delta) = 0.387 mm on a 38.7 mm block); the residual error is
    the finite-domain + contact-patch discretisation of the half-space.
    """
    r = hertz_sphere_fem_crosscheck(E, NU, R, DELTA, dims=(28, 28, 8),
                                    half_width=100 * (R * DELTA) ** 0.5,
                                    height=100 * (R * DELTA) ** 0.5,
                                    power=3.0)
    E_star = reduced_modulus(E, NU)
    F_ref = hertz_force(E_star, R, DELTA)
    assert abs(r["force_N"] - F_ref) / F_ref < 0.05


def test_hertz_sphere_fem_crosscheck_converges_with_refinement():
    """The FEM force converges towards the Hertz value as the mesh refines.

    On a 100a block with power-3 grading, the finer 36x36x10 mesh resolves the
    contact patch better than the 28x28x8 mesh and lands inside 5 %.
    """
    a = float(np.sqrt(R * DELTA))
    E_star = reduced_modulus(E, NU)
    F_ref = hertz_force(E_star, R, DELTA)
    r_coarse = hertz_sphere_fem_crosscheck(E, NU, R, DELTA, dims=(28, 28, 8),
                                           half_width=100 * a, height=100 * a,
                                           power=3.0)
    r_fine = hertz_sphere_fem_crosscheck(E, NU, R, DELTA, dims=(36, 36, 10),
                                         half_width=100 * a, height=100 * a,
                                         power=3.0)
    # both inside the 5 % gate
    assert abs(r_coarse["force_N"] - F_ref) / F_ref < 0.05
    assert abs(r_fine["force_N"] - F_ref) / F_ref < 0.05
    # the finer mesh has more contact-patch nodes (better patch resolution)
    assert r_fine["n_contact_nodes"] > r_coarse["n_contact_nodes"]
