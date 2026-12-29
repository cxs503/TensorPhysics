"""Unit tests for the AG-02 shape-parameter gradient gate kit.

Covers the three tools added to ``tests/gradcheck_kit.py`` for the SUBOFF
shape-parameter gate (TensorBench TP-AD-SUBOFF-CT-GEOM-GRAD):

1. ``shape_param_fd_sweep`` / ``check_shape_param_grad`` -- per-parameter
   relative error of an AD gradient against a centred finite difference,
   max over parameters and the two relative steps {1e-2, 1e-3};
2. ``geometry_gate_check`` -- Cb, L/B and volume of a voxelised hull against
   the mother geometry, with written tolerances;
3. ``negative_control_check`` -- a deliberately-wrong gradient must be
   caught by the gate.

The analytic fixtures are deliberately *not* the LBM solver: the kit is
shared by the tensor-series repositories and must be testable in isolation.
The end-to-end LBM regression (gradient correct -> green, perturbed -> red)
lives in ``tests/test_suboff_ct_geom_grad_lbm_regression.py``.
"""
from __future__ import annotations

import math

import pytest

from gradcheck_kit import (
    SHAPE_FD_STEPS,
    check_shape_param_grad,
    geometry_gate_check,
    negative_control_check,
    shape_param_fd_sweep,
    shape_param_grad_max_error,
)

# The seven SUBOFF shape parameters (TensorLBM DIFF_PARAM_NAMES), mother values.
SUBOFF_PARAMS = (
    "r_over_l",
    "sail_scale",
    "fin_scale",
    "l_over_d_mult",
    "nose_len_mult",
    "stern_len_mult",
    "sail_x_mult",
)
MOTHER = {
    "r_over_l": 0.058343057176196034,
    "sail_scale": 1.0,
    "fin_scale": 1.0,
    "l_over_d_mult": 1.0,
    "nose_len_mult": 1.0,
    "stern_len_mult": 1.0,
    "sail_x_mult": 1.0,
}


def _analytic_drag(values: dict[str, float], dtype: str) -> float:
    """A smooth analytic drag functional with known gradients.

    ``Cd = 2 r^2 + (l-1)^2 + 0.5 (n-1) + 0.3 (s-1)``; the appendage axes
    (sail_scale, fin_scale, sail_x_mult) are deliberately flat so the
    0/0 cells of the bare-hull comparison are exercised.
    """
    r = values["r_over_l"]
    l = values["l_over_d_mult"]
    n = values["nose_len_mult"]
    s = values["stern_len_mult"]
    return 2.0 * r * r + (l - 1.0) ** 2 + 0.5 * (n - 1.0) + 0.3 * (s - 1.0)


def _analytic_ad(dtype: str) -> dict[str, float]:
    """Exact gradients of :func:`_analytic_drag` at the mother values."""
    return {
        "r_over_l": 4.0 * MOTHER["r_over_l"],
        "sail_scale": 0.0,
        "fin_scale": 0.0,
        "l_over_d_mult": 2.0 * (MOTHER["l_over_d_mult"] - 1.0),
        "nose_len_mult": 0.5,
        "stern_len_mult": 0.3,
        "sail_x_mult": 0.0,
    }


# -- 1. per-parameter centred-FD sweep --------------------------------------


def test_shape_param_fd_sweep_returns_per_param_per_step():
    sweep = shape_param_fd_sweep(
        _analytic_drag, _analytic_ad, SUBOFF_PARAMS, MOTHER, steps=SHAPE_FD_STEPS
    )
    assert set(sweep) == set(SUBOFF_PARAMS)
    for p in SUBOFF_PARAMS:
        assert set(sweep[p]) == set(SHAPE_FD_STEPS)
    # the analytic AD is exact: every live parameter is at the FD rounding floor
    for p in ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"):
        assert max(sweep[p].values()) < 1e-6, (p, sweep[p])
    # the flat appendage axes are 0/0 -> 0
    for p in ("sail_scale", "fin_scale", "sail_x_mult"):
        assert max(sweep[p].values()) == 0.0, (p, sweep[p])


def test_shape_param_grad_max_error_is_the_worst_cell():
    sweep = shape_param_fd_sweep(
        _analytic_drag, _analytic_ad, SUBOFF_PARAMS, MOTHER, steps=SHAPE_FD_STEPS
    )
    worst = shape_param_grad_max_error(sweep)
    assert worst == max(max(v.values()) for v in sweep.values())
    assert worst < 1e-6


def test_check_shape_param_grad_passes_the_analytic_fixture():
    sweep = shape_param_fd_sweep(
        _analytic_drag, _analytic_ad, SUBOFF_PARAMS, MOTHER, steps=SHAPE_FD_STEPS
    )
    worst = check_shape_param_grad(sweep, tol=0.01, name="analytic")
    assert worst < 0.01


def test_check_shape_param_grad_rejects_a_wrong_gradient():
    # a wrong AD gradient (r_over_l off by 10 %) must exceed the 1 % tolerance
    def wrong_ad(dtype: str) -> dict[str, float]:
        g = _analytic_ad(dtype)
        g["r_over_l"] = g["r_over_l"] * 1.1
        return g

    sweep = shape_param_fd_sweep(
        _analytic_drag, wrong_ad, SUBOFF_PARAMS, MOTHER, steps=SHAPE_FD_STEPS
    )
    with pytest.raises(AssertionError, match="r_over_l"):
        check_shape_param_grad(sweep, tol=0.01, name="wrong")


def test_check_shape_param_grad_rejects_a_vacuous_sweep():
    # every parameter flat -> the comparison is vacuous and must be rejected
    def flat_drag(values: dict[str, float], dtype: str) -> float:
        return 1.0

    def flat_ad(dtype: str) -> dict[str, float]:
        return {p: 0.0 for p in SUBOFF_PARAMS}

    sweep = shape_param_fd_sweep(
        flat_drag, flat_ad, SUBOFF_PARAMS, MOTHER, steps=SHAPE_FD_STEPS
    )
    with pytest.raises(AssertionError, match="vacuous"):
        check_shape_param_grad(sweep, tol=0.01, name="flat")


# -- 2. geometry gate -------------------------------------------------------


def test_geometry_gate_check_passes_the_mother_hull():
    # the calibrated DARPA SUBOFF mother geometry (tensorphysics.geometry_fidelity)
    dev = geometry_gate_check(
        cb=0.622004411368254,
        l_over_d=8.574803149606298,
        nabla=0.6992118185852084,
        cb_ref=0.622004411368254,
        l_over_d_ref=8.574803149606298,
        nabla_ref=0.6992118185852084,
        name="mother",
    )
    assert all(v < 1e-12 for v in dev.values())


def test_geometry_gate_check_accepts_a_voxelised_hull_within_tolerance():
    # a soft-sigmoid voxelised hull at 4.8 % Cb / volume and 0.04 % L/D
    # (the L=80 LBM run point) must pass the written 5 % / 1 % tolerances
    dev = geometry_gate_check(
        cb=0.6516,
        l_over_d=8.5700,
        nabla=0.733,
        cb_ref=0.622004411368254,
        l_over_d_ref=8.574803149606298,
        nabla_ref=0.6992118185852084,
        name="voxelised-L80",
    )
    assert dev["cb_rel"] < 5e-2
    assert dev["l_over_d_rel"] < 1e-2
    assert dev["nabla_rel"] < 5e-2


def test_geometry_gate_check_rejects_a_coarse_hull():
    # the L=12 voxelised hull (Cb ~ 0.00885085) is far outside the gate
    with pytest.raises(AssertionError, match="geometry gate failed"):
        geometry_gate_check(
            cb=0.0085,
            l_over_d=8.5700,
            nabla=0.0096,
            cb_ref=0.622004411368254,
            l_over_d_ref=8.574803149606298,
            nabla_ref=0.6992118185852084,
            name="coarse-L12",
        )


# -- 3. negative control ----------------------------------------------------


def test_negative_control_catches_a_perturbed_gradient():
    # a sweep whose r_over_l AD gradient is deliberately scaled by 1.1 must
    # be caught by the gate (the negative control itself must not raise)
    def wrong_sweep() -> dict[str, dict[float, float]]:
        def wrong_ad(dtype: str) -> dict[str, float]:
            g = _analytic_ad(dtype)
            g["r_over_l"] = g["r_over_l"] * 1.1
            return g

        return shape_param_fd_sweep(
            _analytic_drag, wrong_ad, SUBOFF_PARAMS, MOTHER, steps=SHAPE_FD_STEPS
        )

    negative_control_check(wrong_sweep, tol=0.01, name="perturbed-r_over_l")


def test_negative_control_fails_when_the_gate_accepts_the_wrong_gradient():
    # if the tolerance is loosened to 20 % the 10 % perturbation is accepted,
    # and the negative control must then report that it was not caught
    def wrong_sweep() -> dict[str, dict[float, float]]:
        def wrong_ad(dtype: str) -> dict[str, float]:
            g = _analytic_ad(dtype)
            g["r_over_l"] = g["r_over_l"] * 1.1
            return g

        return shape_param_fd_sweep(
            _analytic_drag, wrong_ad, SUBOFF_PARAMS, MOTHER, steps=SHAPE_FD_STEPS
        )

    with pytest.raises(AssertionError, match="negative control not caught"):
        negative_control_check(wrong_sweep, tol=0.20, name="loosened")
