"""Regress exact cancellation without hiding real small momentum."""
import math

import numpy as np
import pytest

from tensorphysics.lbm_dem_momentum.moments import momentum_density


@pytest.mark.parametrize("shape", [(9,), (9, 11), (9, 8, 8)])
def test_opposite_pairs_cancel_exactly(shape):
    rng = np.random.default_rng(1729)
    f = rng.uniform(0.01, 0.9, size=shape)
    for i, j in ((1, 3), (2, 4), (5, 7), (6, 8)):
        f[j] = f[i]
    px, py = momentum_density(f)
    np.testing.assert_array_equal(px, np.zeros(shape[1:]))
    np.testing.assert_array_equal(py, np.zeros(shape[1:]))


def test_moment_matches_independent_scalar_sum():
    rng = np.random.default_rng(27)
    f = rng.uniform(0.01, 0.9, size=(9, 31))
    c = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
         (1, 1), (-1, 1), (-1, -1), (1, -1))
    expected = np.array([[math.fsum(float(f[i, j]) * c[i][axis]
                                    for i in range(9))
                          for j in range(f.shape[1])] for axis in range(2)])
    np.testing.assert_allclose(momentum_density(f), expected, rtol=0, atol=4e-16)


def test_one_ulp_nonzero_momentum_is_not_clipped():
    f = np.ones(9)
    f[1] = np.nextafter(f[1], np.inf)
    f[2] = np.nextafter(f[2], 0.0)
    px, py = momentum_density(f)
    assert px == f[1] - f[3] != 0
    assert py == f[2] - f[4] != 0


@pytest.mark.parametrize("shape", [(8, 8), (9, 7), (32, 16)])
def test_solver_rest_state_remains_exact_at_every_step(shape):
    from tensorphysics.lbm_dem_momentum.fluid import LBMFluid2D

    fl = LBMFluid2D(*shape, tau=0.6)
    for _ in range(20):
        diag = fl.step()
        np.testing.assert_array_equal(diag.momentum, np.zeros(2))
        np.testing.assert_array_equal(fl.ux, np.zeros(shape))
        np.testing.assert_array_equal(fl.uy, np.zeros(shape))
        assert fl.mass() == pytest.approx(float(math.prod(shape)), rel=1e-14)
