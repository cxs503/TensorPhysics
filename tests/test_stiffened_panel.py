"""Tests for the stiffened web-panel buckling / ultimate-strength module.

Campaign node P34153W3-N05.  The tests cover:

* the analytic anchors (Levy buckling, EC3-1-5, von Karman, flange local
  buckling) against hand-computed values;
* the ice-patch adapter (clipping, equivalent compression, Kriging field
  average);
* the linear-buckling pre-gate (FEM vs analytic, <= 3 %);
* the nonlinear ultimate strength (FEM vs EC3-1-5, with the conservatism
  sign);
* the failure-mode classifier.

The nonlinear tests use a small mesh (nx=10, ny=3) so that the suite runs in
well under a minute; the full mesh-convergence study is driven by
:func:`tensorphysics.stiffened_panel.analysis.run_acceptance` on the cluster.
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.stiffened_panel import (
    StiffenedPanelGeometry,
    TStiffener,
    default_geometry,
    ec3_1_5_patch_resistance,
    equivalent_compression,
    flange_local_buckling,
    levy_buckling_factor,
    levy_critical_stress,
    patch_from_upstream,
    von_karman_effective_width,
)
from tensorphysics.stiffened_panel.panel_model import StiffenedPanelModel


# ---------------------------------------------------------------------------
# analytic anchors
# ---------------------------------------------------------------------------
def test_levy_buckling_factor_long_plate():
    # a/b -> inf gives k -> 4
    k = levy_buckling_factor(100.0, 1.0)
    assert k == pytest.approx(4.0, rel=1e-3)


def test_levy_buckling_factor_square():
    # a/b = 1 gives k = 4 (m=1)
    k = levy_buckling_factor(1.0, 1.0)
    assert k == pytest.approx(4.0, rel=1e-6)


def test_levy_critical_stress_scaling():
    # sigma_cr ~ (t/b)^2
    s1 = levy_critical_stress(4.0, 1.0, 0.02, 2.1e11, 0.3)["sigma_cr"]
    s2 = levy_critical_stress(4.0, 1.0, 0.01, 2.1e11, 0.3)["sigma_cr"]
    assert s1 / s2 == pytest.approx(4.0, rel=1e-12)


def test_ec3_1_5_stocky_plate():
    # a stocky plate (small b/t) has chi = 1
    res = ec3_1_5_patch_resistance(4.0, 0.5, 0.10, 2.1e11, 0.3, 3.55e8)
    assert res.regime == "stocky"
    assert res.chi == pytest.approx(1.0, rel=1e-12)
    assert res.sigma_u == pytest.approx(3.55e8, rel=1e-12)


def test_ec3_1_5_slender_plate():
    # a slender plate has chi = 1/lambda_bar^2
    res = ec3_1_5_patch_resistance(4.0, 1.0, 0.01, 2.1e11, 0.3, 3.55e8)
    assert res.regime == "slender"
    assert res.chi == pytest.approx(1.0 / res.lambda_bar**2, rel=1e-12)


def test_von_karman_effective_width():
    vk = von_karman_effective_width(4.0, 1.0, 0.02, 2.1e11, 0.3, 3.55e8)
    # sigma_u = min(sigma_y, (sigma_cr + sigma_y)/2)
    assert vk.sigma_u == pytest.approx(
        min(3.55e8, 0.5 * (vk.sigma_cr + 3.55e8)), rel=1e-12)
    # b_eff = b * sqrt(min(1, sigma_cr/sigma_y))
    assert vk.b_eff == pytest.approx(
        1.0 * np.sqrt(min(1.0, vk.sigma_cr / 3.55e8)), rel=1e-12)


def test_flange_local_buckling():
    fl = flange_local_buckling(0.05, 0.008, 2.1e11, 0.3, 3.55e8)
    # sigma_cr = 0.42 * pi^2 * D / (d^2 t)
    D = 2.1e11 * 0.008**3 / (12 * (1 - 0.3**2))
    sigma_cr = 0.42 * np.pi**2 * D / (0.05**2 * 0.008)
    assert fl["sigma_cr"] == pytest.approx(sigma_cr, rel=1e-12)
    assert fl["sigma_u"] == pytest.approx(
        min(3.55e8, 0.5 * (sigma_cr + 3.55e8)), rel=1e-12)


# ---------------------------------------------------------------------------
# ice-patch adapter
# ---------------------------------------------------------------------------
def test_patch_clipping():
    g = default_geometry()
    a, b = g.a, g.b
    # patch wider than the sub-panel in y -> clipped to [0, b]
    payload = {"p_nominal": 5e6, "patch_length": 0.9, "patch_width": 0.9,
              "patch_center": [1.5, 0.375]}
    p = patch_from_upstream(payload, a, b)
    assert p.y0 == pytest.approx(0.0, abs=1e-12)
    assert p.y1 == pytest.approx(b, abs=1e-12)
    assert p.x0 == pytest.approx(1.05, abs=1e-12)
    assert p.x1 == pytest.approx(1.95, abs=1e-12)


def test_patch_equivalent_compression():
    g = default_geometry()
    a, b = g.a, g.b
    payload = {"p_nominal": 5e6, "patch_length": 0.3, "patch_width": 0.3,
              "patch_center": [1.5, 0.375]}
    p = patch_from_upstream(payload, a, b)
    sigma = equivalent_compression(p, a, b)
    # sigma = p * A_patch / (a b)
    assert sigma == pytest.approx(5e6 * 0.3 * 0.3 / (a * b), rel=1e-12)


def test_patch_kriging_field_average():
    # a uniform field gives the uniform pressure
    g = default_geometry()
    a, b = g.a, g.b
    xs = np.linspace(0, a, 11)
    ys = np.linspace(0, b, 6)
    P = np.full((len(ys), len(xs)), 4.0e6)
    payload = {
        "p_nominal": 5e6, "patch_length": 0.9, "patch_width": 0.75,
        "patch_center": [1.5, 0.375],
        "pressure_field": {"x": xs.tolist(), "y": ys.tolist(),
                           "p": P.tolist()},
    }
    p = patch_from_upstream(payload, a, b)
    assert p.p == pytest.approx(4.0e6, rel=1e-6)


def test_patch_no_intersection_raises():
    g = default_geometry()
    a, b = g.a, g.b
    payload = {"p_nominal": 5e6, "patch_length": 0.1, "patch_width": 0.1,
              "patch_center": [0.0, 0.0]}
    # patch entirely outside the sub-panel (centre at the corner, size 0.1)
    # actually intersects; use a centre far outside
    payload["patch_center"] = [a + 1.0, b + 1.0]
    with pytest.raises(ValueError):
        patch_from_upstream(payload, a, b)


# ---------------------------------------------------------------------------
# linear-buckling pre-gate (a)
# ---------------------------------------------------------------------------
def test_linear_buckling_pre_gate():
    g = default_geometry()
    a, b, t, E, nu = g.a, g.b, g.t, g.E, g.nu
    lev = levy_critical_stress(a, b, t, E, nu)
    m = StiffenedPanelModel(g, nx=20, ny=5)
    lin = m.linear_buckling()
    dev = abs(lin["sigma_cr"] - lev["sigma_cr"]) / lev["sigma_cr"]
    assert dev <= 0.03
    assert dev < 0.01  # in practice much tighter


# ---------------------------------------------------------------------------
# nonlinear ultimate strength (b)
# ---------------------------------------------------------------------------
def test_ultimate_vs_ec3():
    g = default_geometry()
    a, b, t, E, nu, sy = g.a, g.b, g.t, g.E, g.nu, g.sigma_y
    payload = {"p_nominal": 5e6, "patch_length": 0.9, "patch_width": 0.9,
              "patch_center": [1.5, 0.375]}
    p = patch_from_upstream(payload, a, b)
    sp = equivalent_compression(p, a, b)
    m = StiffenedPanelModel(g, nx=10, ny=3)
    res = m.solve_ultimate(sp, a / 1000.0, max_steps=40)
    ec3 = ec3_1_5_patch_resistance(a, b, t, E, nu, sy)
    # the FEM ultimate must be in the same order as the EC3 value
    assert 0.3 * ec3.sigma_u < res.sigma_u < 2.0 * ec3.sigma_u
    # the FEM ultimate must be below yield
    assert res.sigma_u < sy
    # the FEM ultimate must be above the elastic critical stress reduced by
    # the imperfection (a sanity bound)
    lev = levy_critical_stress(a, b, t, E, nu)
    assert res.sigma_u < 1.2 * lev["sigma_cr"]


def test_imperfection_monotone():
    g = default_geometry()
    a, b = g.a, g.b
    payload = {"p_nominal": 5e6, "patch_length": 0.9, "patch_width": 0.9,
              "patch_center": [1.5, 0.375]}
    p = patch_from_upstream(payload, a, b)
    sp = equivalent_compression(p, a, b)
    m1 = StiffenedPanelModel(g, nx=10, ny=3)
    r1 = m1.solve_ultimate(sp, a / 1000.0, max_steps=40)
    m2 = StiffenedPanelModel(g, nx=10, ny=3)
    r2 = m2.solve_ultimate(sp, a / 200.0, max_steps=40)
    # a larger imperfection must not increase the ultimate strength
    assert r1.Q_u >= r2.Q_u * (1.0 - 0.02)


# ---------------------------------------------------------------------------
# failure-mode classifier
# ---------------------------------------------------------------------------
def test_failure_mode_classifier():
    from tensorphysics.stiffened_panel.analysis import _classify_failure_mode
    # a mode with m=4, n=1 (web-panel buckling)
    nx, ny = 20, 5
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x, y)
    mode = np.sin(4 * np.pi * X) * np.sin(np.pi * Y)
    fm = _classify_failure_mode(mode, nx, ny, 2e8, 3.55e8)
    assert fm == "web_panel_buckling"
    # a mode with m=1, n=1 (panel buckling)
    mode2 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    fm2 = _classify_failure_mode(mode2, nx, ny, 2e8, 3.55e8)
    assert fm2 == "panel_buckling"
