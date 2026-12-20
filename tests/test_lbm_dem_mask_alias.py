import numpy as np
from tensorphysics.lbm_dem_momentum.fluid import LBMFluid2D, FLUID
from tensorphysics.lbm_dem_momentum.lattice import C

def independent_momentum(s):
    return np.einsum('ia,ixy->a', C, s.f)

def test_reused_geometry_mask_preserves_conversion_accounting():
    s = LBMFluid2D(12, 10)
    s.set_state(1.0, 0.03, -0.02)
    mask = np.zeros((12,10), dtype=bool)
    mask[4:7,3:6] = True
    vel = np.array([[0.01,0.005]])
    s.apply_mask(mask, np.where(mask,0,FLUID), vel)
    before = independent_momentum(s)
    # Common caller pattern: reuse a mutable geometry buffer for next step.
    mask[:] = False
    mask[5:8,3:6] = True
    fluid, particle = s.apply_mask(mask, np.where(mask,0,FLUID), vel)
    after = independent_momentum(s)
    np.testing.assert_allclose(after-before,fluid,atol=1e-12,rtol=0)
    np.testing.assert_allclose(after-before+particle[0],0,atol=1e-12,rtol=0)
    assert np.all(s.f[:,mask] == 0)
    assert np.all(s.rho[~mask] > 0)

def test_geometry_buffers_owned_by_solver():
    s=LBMFluid2D(12,10)
    mask=np.zeros((12,10),dtype=bool); mask[4,4]=True
    vel=np.array([[0.01,0.005]])
    s.apply_mask(mask,np.where(mask,0,FLUID),vel)
    mask[4,4]=False; vel[:]=0
    assert s.solid[4,4]
    np.testing.assert_array_equal(s.particle_velocity,[[0.01,0.005]])
