"""Physical energy units and origin work for the axisymmetric plate."""
import numpy as np
import pytest

from tensorphysics.fem_ice_plate.cohesive_zone import CohesiveHinge
from tensorphysics.fem_ice_plate.foundation_plate import (
    plate_flexural_rigidity, solve_axisym_plate_foundation,
)


@pytest.mark.parametrize("n_el,G_p,reference", [
    (30, 0., 285.267913655),
    (30, 1e5, 280.985991231),
    (60, 0., 285.277624012),
    (60, 1e5, 280.995601544),
])
def test_intact_plate_reports_total_joules(n_el, G_p, reference):
    # Independent full-azimuth FE stiffness/load assembly (10-point Gauss,
    # direct force control) at P=100 kN. Reference uses 1/2 u.T K u.
    D = plate_flexural_rigidity(5e9, 1., .3)
    k = 9810.
    l = (D / k)**.25
    kw = dict(D=D, nu=.3, k=k, patch_radius=.2*l,
              n_el=n_el, grading=1.6, G_p=G_p, tol=1e-8)
    trial = solve_axisym_plate_foundation(**kw, w_center_steps=np.array([.005]))
    target = .005 * 1e5 / trial.load_factor[-1]
    one = solve_axisym_plate_foundation(**kw, w_center_steps=np.array([target]))
    ramp = solve_axisym_plate_foundation(**kw, w_center_steps=np.linspace(0,target,5)[1:])
    assert one.load_factor[-1] == pytest.approx(1e5, rel=1e-6)
    for res in (one, ramp):
        eb = res.energy_balance()
        assert eb["W_ext"] == pytest.approx(reference, rel=2e-6)
        assert eb["stored"] == pytest.approx(reference, rel=2e-6)
        assert eb["residual_rel"] < 1e-6


def test_active_crack_is_placed_at_requested_radius():
    D = plate_flexural_rigidity(5e9, 1., .3)
    k = 9810.
    l = (D/k)**.25
    rc = .3*l
    hinge = CohesiveHinge.from_fracture_energy(.7e6/6, 20., 1.)
    res = solve_axisym_plate_foundation(
        D, .3, k, patch_radius=.2*l, n_el=80, grading=1.6,
        crack_radius=rc, hinge=hinge, w_center_steps=np.array([1e-5]),
        tol=1e-8)
    assert np.min(np.abs(res.r-rc)) == 0.
    assert np.all(np.diff(res.r)>0)
