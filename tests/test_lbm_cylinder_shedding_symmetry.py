"""Regression tests for the Re=100 cylinder benchmark (TP-DRAG-CYLINDER-RE100).

Round 1 of the benchmark failed with C_D = 1.1375 against the Williamson (1996)
reference 1.31 (13.2 % low).  Two defects were found in the solver:

1. **Symmetry breaking is only left to float32 round-off.**  Grid, body mask,
   inlet profile and the potential-flow initial field are all *exactly* mirror
   symmetric about the centre line and every operation of the scheme is
   element-wise, so the mirror-symmetric state is a fixed point up to round-off
   (measured |u(y) - u(ny-1-y)| ~ 5e-7, C_L ~ 1e-7).  The Re > 47 instability
   is therefore seeded only by round-off and needs ~100 convective time units
   to reach the shedding limit cycle, which is longer than the horizon the
   round-1 benchmark used (60 D/U).  ``LBMConfig.perturbation`` adds a
   deterministic transverse-velocity kick that makes the transition fast and
   reproducible (saturation 55 D/U instead of 135 D/U) without changing the
   final state (|C_L| = 0.439 vs 0.438).

2. **Wall-force estimator missing the shear term.**  ``wall_force_integral``
   is documented as ``F = -int p n ds + int tau_w t ds`` but integrated the
   pressure term only, so the independent cross-check of the momentum-exchange
   drag was low by the whole friction contribution (12-29 % at Re = 40-200).

Both tests fail on the pre-fix code and pass after it.  They use a small
lattice (150 x 100 nodes) and stay in the second-to-ten-second range.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorphysics.lbm_bem_cross.lbm import CylinderLBM, LBMConfig  # noqa: E402


def _cfg(**kw) -> LBMConfig:
    base = dict(re=100.0, diameter=10, u_in=0.08, up_d=5, down_d=10,
                half_width_d=5, init="potential")
    base.update(kw)
    return LBMConfig(**base)


def _mirror_error(sim: CylinderLBM) -> tuple[float, float]:
    """max |u(y) - u(ny-1-y)| and max |v(y) + v(ny-1-y)| (mirror about cy0)."""
    u = sim.u.astype(np.float64)
    v = sim.v.astype(np.float64)
    return float(np.abs(u - u[::-1, :]).max()), float(np.abs(v + v[::-1, :]).max())


def test_perturbation_breaks_mirror_symmetry():
    """The unperturbed set-up stays symmetric; the kick seeds the instability."""
    ctrl = CylinderLBM(_cfg(perturbation=0.0))
    probe_c = ctrl.run(2400, probe_every=400)
    du_c, dv_c = _mirror_error(ctrl)
    cl_c = max(abs(p["cl"]) for p in probe_c)
    # control: symmetric branch is an exact fixed point (float32 round-off only)
    assert max(du_c, dv_c) < 1e-4, (du_c, dv_c)
    assert cl_c < 1e-5, cl_c

    sim = CylinderLBM(_cfg(perturbation=0.05))
    probe = sim.run(2400, probe_every=400)
    du, dv = _mirror_error(sim)
    cl = np.array([abs(p["cl"]) for p in probe])
    # treatment: symmetry broken at the level of the kick, lift grows
    assert max(du, dv) > 1e-3, (du, dv)
    assert cl[-1] > 1e-2, cl
    assert cl[-2:].mean() > 3.0 * cl[:3].mean(), cl
    # and the symmetric control never produced any lift to compare against
    assert cl[-1] > 1e3 * cl_c


def test_wall_force_integral_matches_momentum_exchange():
    """The wall-force cross-check must agree with the momentum-exchange drag.

    Pressure-only (the pre-fix estimator) is 12-29 % low at these Reynolds
    numbers; with the wall-shear term restored the two estimators agree to
    better than 5 % (first-order quadrature on the first fluid ring).
    """
    for re in (40.0, 100.0, 200.0):
        sim = CylinderLBM(_cfg(re=re))
        sim.run(2400, probe_every=400)
        sim.step(1)                       # one step -> instantaneous force
        cd_mx, _ = sim.coefficients()
        cd_wall, _ = sim.wall_force_integral()
        rel = abs(cd_wall - cd_mx) / abs(cd_mx)
        assert rel < 0.05, (re, cd_mx, cd_wall, rel)


def test_wall_force_integral_decomposes_pressure_and_shear():
    """Both contributions are exposed and sum to the reported total."""
    sim = CylinderLBM(_cfg(re=100.0))
    sim.run(1200, probe_every=400)
    cd_p, cl_p, cd_v, cl_v = sim.wall_force_integral(parts=True)
    cd_tot, cl_tot = sim.wall_force_integral()
    assert abs((cd_p + cd_v) - cd_tot) < 1e-12
    assert abs((cl_p + cl_v) - cl_tot) < 1e-12
    # the shear share at Re = 100 is ~15-20 % of the drag, i.e. not negligible
    assert 0.05 < cd_v / cd_tot < 0.40, (cd_v, cd_tot)
