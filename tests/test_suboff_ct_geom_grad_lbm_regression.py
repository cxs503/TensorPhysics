"""LBM-scope regression for the AG-02 SUBOFF shape-parameter gradient gate.

TensorBench TP-AD-SUBOFF-CT-GEOM-GRAD, per-solver regression (spec (d)):
the LBM scope's AD gradient of the bare-hull drag coefficient must agree with
a centred finite difference within 1 % (green), and a deliberately-wrong
gradient must be caught (red).

The green leg uses the TensorPhysics AD entry (the leaf-tensor ``r_over_l``
normalisation of :mod:`benchmarks.suboff_ct_geom_grad.workload`), which makes
``d(Cd)/d(r_over_l)`` the derivative of the *coefficient* -- the spec's drag
functional.  The red leg uses the solver-native ``suboff_drag_loss`` whose
diameter normalisation is a plain float: its ``r_over_l`` gradient is the
derivative of the *force* only and deviates from the coefficient's centred
difference by ~300 % at this scale, so the gate must reject it.

Runs at ``L = 12``, ``n_steps = 4`` (under a minute on the CPU runner; the
geometry gate is not part of this regression -- it is exercised by the
workload and by ``test_gradcheck_suboff_geom_grad``).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

_BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "suboff_ct_geom_grad"
for _p in ("/root/tensor-ecosystem/TensorLBM/src", str(_BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensorlbm.autograd_path import obstacle_force  # noqa: E402
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_cad import SuboffConfig  # noqa: E402

import workload as w  # noqa: E402  (the AG-02 workload module)

# the regression runs at the small lattice; the workload's module-level run
# point is overridden so the FD reference and the AD share the same scale
L = 12.0
STEPS = 4
TOL = 0.01
w.L = L
w.N_STEPS = STEPS


def _ad_gradients(dtype: str, *, leaf_normalisation: bool) -> dict[str, float]:
    """AD gradients of the drag coefficient at the mother values."""
    cfg = SuboffAdConfig(
        L=L, n_steps=STEPS, device="cpu", dtype=dtype, solver="gemm",
        checkpoint=False, mults={},
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64")
    run = suboff_bare_hull_rollout(geom, cfg)
    if leaf_normalisation:
        loss = w._drag_coeff_tensor(run, cfg, geom)
    else:
        loss = suboff_drag_loss(run, cfg)
    loss.backward()
    return {
        n: (0.0 if getattr(geom.params, n).grad is None else float(getattr(geom.params, n).grad))
        for n in DIFF_PARAM_NAMES
    }


# the four hull axes carry the real gradients; the three appendage axes are
# flat (the bare hull does not use them) and their 0/0 cells are asserted
# directly without a finite-difference rollout
_HULL_AXES = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")


def _fd_reference() -> dict[str, dict[float, float]]:
    """FP64 centred-FD reference of the drag coefficient, both steps (hull axes)."""
    mother = SuboffConfig()
    base = {n: float(getattr(mother, n)) for n in DIFF_PARAM_NAMES}
    fd = {}
    for p in _HULL_AXES:
        x0 = base[p]
        fd[p] = {}
        for s in w.FD_STEPS:
            h = s * x0
            f_plus = w._lbm_drag({**base, p: x0 + h}, "float64")
            f_minus = w._lbm_drag({**base, p: x0 - h}, "float64")
            fd[p][s] = (f_plus - f_minus) / (2.0 * h)
    return fd


def _rel(ad: float, fd: float) -> float:
    if abs(fd) == 0.0 and abs(ad) == 0.0:
        return 0.0
    if abs(fd) == 0.0:
        return float("inf")
    return abs(ad - fd) / abs(fd)


@pytest.fixture(scope="module")
def fd_reference():
    return _fd_reference()


def test_lbm_gradient_correct_with_leaf_normalisation(fd_reference):
    """Green: the TensorPhysics AD entry agrees with the FP64 centred FD."""
    g64 = _ad_gradients("float64", leaf_normalisation=True)
    g32 = _ad_gradients("float32", leaf_normalisation=True)
    for p in _HULL_AXES:
        for s in w.FD_STEPS:
            assert _rel(g64[p], fd_reference[p][s]) <= TOL, (p, s, g64[p], fd_reference[p][s])
            assert _rel(g32[p], fd_reference[p][s]) <= 1e-3, (p, s, g32[p], fd_reference[p][s])
    # the appendage axes are flat: AD and FD are both exactly zero (0/0 -> 0)
    for p in ("sail_scale", "fin_scale", "sail_x_mult"):
        assert g64[p] == 0.0 and g32[p] == 0.0, (p, g64[p], g32[p])
    # the comparison is non-vacuous: the four hull axes carry real gradients
    live = [p for p in _HULL_AXES if any(abs(fd_reference[p][s]) > 0 for s in w.FD_STEPS)]
    assert len(live) == 4


def test_lbm_negative_control_solver_native_loss_is_caught(fd_reference):
    """Red: the solver-native float-normalisation gradient must be rejected.

    ``suboff_drag_loss`` normalises by a plain-float ``r_over_l``, so its
    ``r_over_l`` gradient is the derivative of the *force*, not of the
    coefficient; it deviates from the coefficient's centred difference by
    ~300 % at this scale and the gate must raise.
    """
    g_native = _ad_gradients("float64", leaf_normalisation=False)
    r_over_l_rel = max(
        _rel(g_native["r_over_l"], fd_reference["r_over_l"][s]) for s in w.FD_STEPS
    )
    assert r_over_l_rel > TOL, (
        "the negative control must deviate: the native loss is the force "
        f"gradient, measured {r_over_l_rel:.3e} vs the coefficient FD"
    )
    with pytest.raises(AssertionError):
        # the same gate that accepted the leaf-normalisation gradient
        sweep = {
            p: {s: _rel(g_native[p], fd_reference[p][s]) for s in w.FD_STEPS}
            for p in _HULL_AXES
        }
        from gradcheck_kit import check_shape_param_grad

        check_shape_param_grad(sweep, tol=TOL, name="native-loss-negative-control")
