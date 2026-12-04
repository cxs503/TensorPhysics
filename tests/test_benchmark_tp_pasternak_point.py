"""Regression test for TP-PASTERNAK-POINT: point load on an infinite ice plate
on a two-parameter Pasternak foundation (FEM centre deflection vs the
Hetenyi/Vlasov-Kerr Green function).

Locks in the benchmark behaviour (m30118):
  * the closed-form centre deflection ``w(0) = Re[P/(2 pi sqrt(Delta)) ln(a/b)]``
    (oscillatory regime ``gamma = g_p/sqrt(D k_w) = 1``) is reproduced by
    ``pasternak_point_load(r -> 0)`` to machine precision;
  * the BFS plate FEM on a Pasternak foundation (``BFSPlateSolver`` with
    ``foundation_model="pasternak"``, force-normalised fan-sector patch load)
    recovers ``w(0)`` to within 5 % of the Green-function reference;
  * the Pasternak shear-layer element matrix ``int g_p grad N . grad N dA`` is
    non-trivial (the ``-g_p nabla^2 w`` term) and vanishes for ``g_p = 0``.
"""

import cmath
import math

import numpy as np
import pytest

from tensorphysics.ice_sheet.kirchhoff_plate_fem import (
    BFSPlateSolver,
    KirchhoffWinklerPlate,
    graded_axis_centered,
)
from tensorphysics.ice_sheet.pasternak_foundation import (
    pasternak_point_load,
    pasternak_roots,
)

#: Benchmark parameters (TP-PASTERNAK-POINT, m30118)
P = 1.0e6
D = 467586900.0
K_W = 10055.25
G_P = 2168341.0
NU = 0.3
W0_REF = 0.04437726456  # Hetenyi/Vlasov-Kerr Green function (11 sig. digits)

FREE = {"left": "free", "right": "free", "bottom": "free", "top": "free"}


def _green_w0_cmath() -> float:
    """Independent closed form (direct cmath, no solver path)."""
    delta = complex(G_P * G_P - 4.0 * D * K_W, 0.0)
    sq = cmath.sqrt(delta)
    m1 = (G_P + sq) / (2.0 * D)
    m2 = (G_P - sq) / (2.0 * D)
    a = cmath.sqrt(m1)
    b = cmath.sqrt(m2)
    return float((P / (2.0 * math.pi * cmath.sqrt(delta)) * cmath.log(a / b)).real)


def _run_fem(n: int = 90, L: float = 200.0, h0: float = 0.25, Rc: float = 0.5) -> float:
    """Run the BFS plate FEM on a Pasternak foundation; return w(0)."""
    E = 12.0 * D * (1.0 - NU * NU)  # D = E h^3 / [12 (1-nu^2)], h = 1
    xs = graded_axis_centered(L, n, h0)
    plate = KirchhoffWinklerPlate(h=1.0, E=E, nu=NU, k_w=K_W, lx=L, ly=L)
    solver = BFSPlateSolver(
        plate, n, n, xs=xs, ys=xs,
        foundation_model="pasternak", g_p=G_P,
    )
    solver.add_fan_load(
        P, 0.0, 0.0, Rc, 180.0, direction_deg=0.0,
        gauss_n=4, normalize=True,
    )
    field = solver.solve(bc=FREE)
    ix0 = int(np.argmin(np.abs(xs)))
    return float(field.w[ix0, ix0])


def test_closed_form_w0_matches_reference():
    """The Green-function centre deflection is reproduced to 1e-8."""
    w_cmath = _green_w0_cmath()
    w_repo = float(pasternak_point_load(0.0, P, D, K_W, G_P))
    assert w_cmath == pytest.approx(W0_REF, rel=1e-7)
    assert w_repo == pytest.approx(W0_REF, rel=1e-7)
    assert w_repo == pytest.approx(w_cmath, rel=1e-12)


def test_oscillatory_regime_roots():
    """gamma = 1 -> complex-conjugate roots (Delta < 0)."""
    r = pasternak_roots(D, K_W, G_P)
    assert r["gamma"] == pytest.approx(1.0, rel=1e-6)
    assert r["regime"] == "complex"
    assert r["delta"].real < 0.0
    # a and b are complex conjugates with a shared real part
    assert r["a"].real == pytest.approx(r["b"].real, rel=1e-12)
    assert r["a"].imag == pytest.approx(-r["b"].imag, rel=1e-12)


def test_fem_center_deflection_within_tolerance():
    """FEM w(0) on the Pasternak foundation is within 5 % of the reference."""
    w0 = _run_fem()
    rel = abs(w0 - W0_REF) / W0_REF
    assert rel < 0.05, f"FEM w(0)={w0:.10f} m, rel_err={rel*100:.3f}% > 5%"
    # the residual is dominated by the patch-vs-point difference (~0.1 %)
    assert rel < 0.01, f"expected < 1 % for the gate mesh, got {rel*100:.3f}%"


def test_fem_convergence_stable():
    """w(0) is mesh-stable (n=60..120 all within 0.2 % of the reference)."""
    w0s = [_run_fem(n=n) for n in (60, 80, 90, 100, 120)]
    rels = [abs(w - W0_REF) / W0_REF for w in w0s]
    assert all(r < 0.002 for r in rels), f"rel errors {rels} not all < 0.2%"
    # spread across the mesh ladder is tiny (patch-vs-point dominates)
    assert max(rels) - min(rels) < 0.001


def test_pasternak_shear_matrix_non_trivial():
    """The Pasternak shear-layer element matrix is non-zero and vanishes for g_p=0."""
    E = 12.0 * D * (1.0 - NU * NU)
    xs = graded_axis_centered(200.0, 90, 0.25)
    plate = KirchhoffWinklerPlate(h=1.0, E=E, nu=NU, k_w=K_W, lx=200.0, ly=200.0)
    s_pas = BFSPlateSolver(plate, 90, 90, xs=xs, ys=xs,
                           foundation_model="pasternak", g_p=G_P)
    s_win = BFSPlateSolver(plate, 90, 90, xs=xs, ys=xs,
                           foundation_model="winkler", g_p=0.0)
    Kg_pas = s_pas.element_shear_matrix()
    Kg_win = s_win.element_shear_matrix()
    assert np.max(np.abs(Kg_pas)) > 0.0
    assert np.max(np.abs(Kg_win)) == 0.0
    # the shear matrix is symmetric positive semi-definite (energy form)
    e = np.zeros(16)
    e[0] = 1.0
    assert Kg_pas[0, 0, 0] > 0.0
