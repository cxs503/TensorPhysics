"""Analytic reference tests for non-geometric LBM/DEM refinement grids."""
import math

import pytest

from tensorphysics.lbm_dem_momentum.gridscan import richardson_order, richardson_residuals


@pytest.mark.parametrize("ns", [(64, 96, 128), (40, 56, 80), (32, 64, 128)])
@pytest.mark.parametrize("p", [0.8, 1.0, 2.0, -1.0])
def test_known_order(ns, p):
    h = [ns[1] / n for n in ns]
    q = [7.0 + 2.0 * v**p for v in h]
    r1, r2 = ns[1] / ns[0], ns[2] / ns[1]
    order, ref, _ = richardson_residuals(q, r1, fine_ratio=r2)
    assert order == pytest.approx(p, abs=1e-10)
    assert ref == pytest.approx(7.0, abs=1e-10)


def test_nonmonotone():
    assert math.isnan(richardson_order([1, 2, 1], 2))


def test_equal_ratio_legacy_call():
    assert richardson_order([9.0, 7.5, 7.125], 2.0) == pytest.approx(2.0)


@pytest.mark.parametrize("ratio", [1.0, 0.5, float("nan"), float("inf")])
def test_invalid_ratio(ratio):
    with pytest.raises(ValueError):
        richardson_order([4, 2, 1], 2, fine_ratio=ratio)


def test_zero_order_cannot_extrapolate():
    p, ref, residuals = richardson_residuals([1, 2, 3], 2)
    assert p == 0.0
    assert math.isnan(ref)
    assert all(math.isnan(v) for v in residuals)
