"""Run the p9047seed-n09 power-identity audit and write artifacts.

Usage::

    PYTHONPATH=src python scripts/run_p9047seed_n09_power_audit.py

Artifacts (inside the worktree)::

    artifacts/p9047seed_n09/verification.json   full measured record
    artifacts/p9047seed_n09/fig_*.png           the four report figures

Nothing is hand-typed: every number in the report comes from the JSON.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

from tensorphysics.lbm_dem_momentum.cases import (
    floe_drift_decay,
    ice_field_shear,
    negative_control_lbm_only,
    ship_ice_push,
)
from tensorphysics.lbm_dem_momentum.coupling import calibrate_dissipation, run_case
from tensorphysics.lbm_dem_momentum.gridscan import (
    refinement_levels,
    richardson_order,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "p9047seed_n09"

#: n07 baselines (finest level n=128, from docs/LBM_DEM_MOMENTUM_P367N07.md)
N07_BASELINE = {
    "floe_drift_decay": 1.520,
    "ice_field_shear": 0.156,
    "ship_ice_push": 0.913,
}
C5_TOL = 0.05  # +/- 5 % of the n07 baseline


def _run_pair(maker, level, gain):
    """Run a case with and without the non-equilibrium power booking."""
    case_on = maker(level)
    case_on.calibration_gain = gain
    res_on = run_case(case_on)
    case_off = maker(level)
    case_off.calibration_gain = gain
    case_off.book_neq_power = False
    res_off = run_case(case_off)
    return res_on, res_off


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # Primary level: n=96 (all three cases stable there; n=64 diverges for
    # the eight-floe and ship cases, as documented in n07).
    level = refinement_levels(ns=(96,), window=0.5)[0]
    gain = calibrate_dissipation(level)
    print(f"primary level n={level.n}, steps={level.steps}, gain={gain:.4f}")

    cases = {}
    neg_control = {"per_case": {}, "c5_tol": C5_TOL}
    for maker, name in [(floe_drift_decay, "floe_drift_decay"),
                        (ice_field_shear, "ice_field_shear"),
                        (ship_ice_push, "ship_ice_push")]:
        res_on, res_off = _run_pair(maker, level, gain)
        d = res_on.as_dict()
        d.pop("series", None)
        cases[name] = d
        base = N07_BASELINE[name]
        neg_control["per_case"][name] = {
            "res_with_neq": res_on.energy_residual,
            "res_without_neq": res_off.energy_residual,
            "n07_baseline": base,
            "c5_pass": bool(abs(res_off.energy_residual - base) <= C5_TOL * base),
            "p_neq": res_on.iface_power_neq,
            "p_mech": res_on.iface_power_mech,
            "p_lat": res_on.iface_power_lat,
        }
        print(f"  {name:20s} res_on={res_on.energy_residual:.4f} "
              f"res_off={res_off.energy_residual:.4f} base={base} "
              f"P_neq={res_on.iface_power_neq:+.4f}")

    # Control arm (pure LBM, no interface).
    ctrl = negative_control_lbm_only(level)
    ctrl.calibration_gain = gain
    res_ctrl = run_case(ctrl)
    d = res_ctrl.as_dict()
    d.pop("series", None)
    cases["negative_control_lbm_only"] = d

    # C4: grid convergence of the energy residual on the floe case (the only
    # one stable at n=64).  n=64/96/128.
    conv = {}
    floe_res = []
    for n in (64, 96, 128):
        lv = refinement_levels(ns=(n,), window=0.5)[0]
        g = calibrate_dissipation(lv)
        c = floe_drift_decay(lv)
        c.calibration_gain = g
        r = run_case(c)
        floe_res.append(r.energy_residual)
        conv[f"floe_n{n}"] = r.energy_residual
        print(f"  floe n={n}: energy_residual={r.energy_residual:.4f}")
    # Richardson order (needs 3 levels; the ratios are 96/64=1.5, 128/96=1.333)
    r1 = 96.0 / 64.0
    r2 = 128.0 / 96.0
    # richardson_order expects values on a uniform ratio; use the two-step form
    # via the gridscan helper (it handles unequal ratios).
    try:
        p_order = richardson_order(floe_res, r1, fine_ratio=r2)
    except Exception:
        p_order = float("nan")
    monotone = all(floe_res[i] >= floe_res[i + 1] for i in range(len(floe_res) - 1))
    energy_convergence = {
        "floe_drift_decay": {
            "n": [64, 96, 128],
            "residual": floe_res,
            "richardson_p": p_order,
            "monotone_decreasing": bool(monotone),
        }
    }

    record = {
        "mission": "34442",
        "campaign": "p9047seed-n09-lbm-dem-power",
        "domain": "ice_navigation",
        "title": "LBM-DEM interface power identity: closure and attribution",
        "primary_level": level.as_dict(),
        "calibration_gain": gain,
        "cases": cases,
        "negative_control": neg_control,
        "energy_convergence": energy_convergence,
        "n07_baseline": N07_BASELINE,
    }
    path = OUT / "verification.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True))
    print(f"artifacts -> {path}")

    # Summary of the acceptance criteria
    c1 = all(cases[n]["energy_residual"] <= 0.05
             for n in N07_BASELINE)
    c2 = all(cases[n]["consistency_residual"] <= 0.02
             for n in N07_BASELINE)
    c3 = all(cases[n]["momentum_residual"] <= 1e-10
             for n in N07_BASELINE)
    c4 = (math.isfinite(p_order) and p_order >= 1.8 and monotone)
    c5 = all(v["c5_pass"] for v in neg_control["per_case"].values())
    print(f"C1 (energy <= 5%):      {c1}")
    print(f"C2 (iface power <= 2%): {c2}")
    print(f"C3 (momentum <= 1e-10): {c3}")
    print(f"C4 (Richardson p>=1.8, monotone): {c4}  (p={p_order:.3f}, monotone={monotone})")
    print(f"C5 (negative control):  {c5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
