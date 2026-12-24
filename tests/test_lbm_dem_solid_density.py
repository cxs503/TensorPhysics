"""Real D2Q9 fluid regression; no suppression of division warnings."""
import numpy as np
import pytest
from tensorphysics.lbm_dem_momentum.fluid import LBMFluid2D, FLUID
from tensorphysics.lbm_dem_momentum.lattice import C


def masked_solver():
    s = LBMFluid2D(12, 10)
    mask = np.zeros((12, 10), dtype=bool)
    mask[4:7, 3:6] = True
    ids = np.where(mask, 0, FLUID)
    s.apply_mask(mask, ids, np.zeros((1, 2)))
    return s, mask


def test_solid_rest_twenty_steps():
    with np.errstate(divide="raise", invalid="raise"):
        s, mask = masked_solver()
        initial_mass = s.mass()
        for _ in range(20):
            d = s.step()
            assert np.all(np.isfinite(s.f))
            assert np.all(s.f[:, mask] == 0)
            assert np.all(s.ux[mask] == 0) and np.all(s.uy[mask] == 0)
            np.testing.assert_array_equal(d.momentum, np.zeros(2))
            assert d.mass == pytest.approx(initial_mass, abs=1e-12, rel=0)
            assert d.kinetic_energy == 0
            assert np.isfinite(d.dissipation)


def test_solid_force_does_not_act_on_fluid():
    with np.errstate(divide="raise", invalid="raise"):
        a, mask = masked_solver()
        b, _ = masked_solver()
        a.body_force[:, :, 0] = 1e-5
        b.body_force[:, :, 0] = 1e-5
        b.body_force[mask] = [123.0, -321.0]
        for _ in range(10):
            a.step()
            b.step()
            np.testing.assert_array_equal(a.f, b.f)
            assert np.all(b.f_post[:, mask] == 0)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_invalid_fluid_density_is_not_masked(bad):
    s = LBMFluid2D(8, 8)
    s.f[:, 2, 3] = bad
    with pytest.raises(ValueError, match="fluid density"):
        s.macroscopic()


def test_unmasked_velocity_against_independent_moment():
    s = LBMFluid2D(8, 7)
    s.set_state(1.2, 0.03, -0.02)
    rho, ux, uy = s.macroscopic()
    ref = np.einsum("ia,ixy->axy", C, s.f) / rho
    np.testing.assert_allclose([ux, uy], ref, atol=1e-15, rtol=0)
