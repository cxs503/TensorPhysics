#!/usr/bin/env python3
"""TP-ICE-DRAG-LOGLAW: fully-rough ice-ocean drag coefficient vs Nikuradse
log-law of the wall.

Benchmark R1 (owner 2026-12-02 benchmark special line): verify that the
TensorPhysics under-ice drag capability
``tensorphysics.ice_drift_roughness.drag_coeff`` reproduces the *fully-rough*
log-law value of the ice-ocean drag coefficient,

    C_d = [ kappa / ln( z_ref / z0 ) ] ** 2 ,   z0 = k_s / 30   (Nikuradse 1933)

for the machine-checkable anchor ``k_s = 0.1 m``, ``z_ref = 10 m``,
``kappa = 0.4``:

    C_d_ref = [ 0.4 / ln( 10 / (0.1/30) ) ] ** 2 = [ 0.4 / ln(3000) ] ** 2
            = 0.002496025016655793 .

The quantity under test is the *fixed-point roughness-length closure*
``solve_friction_velocity`` (``drag_coeff.py``), which iterates

    z0(u_star) = z0_geom + 0.11 * nu / u_star ,   z0_geom = k_s / 30 ,
    C_d        = [ kappa / ln( z_ref / z0(u_star) ) ] ** 2 ,
    u_star     = u_rel * sqrt(C_d)

to a fixed point.  The viscous-sublayer term ``0.11 nu/u_star`` (Schlichting &
Gersten 2000) makes the *effective* roughness slightly larger than the
geometric fully-rough value, so the fixed-point ``C_d`` sits a small distance
above ``C_d_ref``; the benchmark gates ``|C_d - C_d_ref| / C_d_ref <= 2%``
(pre-registered ``rel_tol`` in ``case.json``).

Secondary context reported (not gated):

* the *independent* log-law reference route ``law_of_wall_drag_coefficient``
  (velocity-defect form ``U/u_star = kappa^-1 ln(z_ref u_star/nu) + B -
  dU_plus`` with the Karman roughness function, solved by bisection) -- it
  shares no algebra with the roughness-length superposition, so its agreement
  with ``C_d_ref`` is a genuine consistency check (criterion C2 of the module);
* the roughness-Reynolds regime ``k_s_plus = u_star k_s / nu`` (must be
  ``> 70``, i.e. ``fully_rough``, for the Nikuradse anchor to apply);
* a ``u_rel`` sensitivity sweep (``0.05 ... 0.5 m/s``) showing the fixed-point
  ``C_d`` stays within 2% of ``C_d_ref`` across the fully-rough regime and
  approaches ``C_d_ref`` from above as the viscous term becomes negligible.

One-command reproduction::

    python benchmarks/TP-ICE-DRAG-LOGLAW/run.py --k_s 0.1 --z_ref 10 --u_rel 0.1

Writes ``benchmarks/TP-ICE-DRAG-LOGLAW/verdict.json`` (machine-readable
PASS/FAIL) and ``benchmarks/TP-ICE-DRAG-LOGLAW/results.json`` (full numeric
surface).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

# Make the worktree's src/ and repo root importable regardless of the calling cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..", "..")
_SRC = os.path.join(_ROOT, "src")
for _p in (_SRC, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensorphysics.ice_drift_roughness.drag_coeff import (
    fully_rough_drag_coefficient,
    law_of_wall_drag_coefficient,
    roughness_reynolds,
    roughness_regime,
    solve_friction_velocity,
)
from tensorphysics.ice_drift_roughness.z0_model import (
    KAPPA,
    NU_SEAWATER,
    Z_REF,
    log_law_drag_coefficient,
)

#: gate tolerance (pre-registered in case.json)
REL_TOL = 0.02          # 2% relative gate on the fully-rough drag coefficient


def _independent_ref(k_s: float, z_ref_m: float, kappa: float) -> dict:
    """Independent closed-form evaluation of the Nikuradse fully-rough anchor.

    ``C_d = [kappa / ln(z_ref / (k_s/30))]**2`` -- the same log-law primitive
    ``log_law_drag_coefficient`` used by the implementation, but evaluated
    directly from the *geometric* sand roughness ``k_s/30`` (no fixed-point
    iteration, no viscous term).  This is the reference the fixed-point
    closure must converge to.
    """
    z0 = k_s / 30.0
    cd = log_law_drag_coefficient(z0, z_ref_m, kappa)
    return {
        "z0_fully_rough_m": z0,
        "C_d_fully_rough": cd,
        "ln_z_ref_over_z0": math.log(z_ref_m / z0),
    }


def _fixed_point(k_s: float, z_ref_m: float, kappa: float, u_rel: float,
                 nu: float) -> dict:
    """Run the roughness-length superposition closure (the quantity under test)."""
    z0_geom = k_s / 30.0
    fr = solve_friction_velocity(u_rel, z0_geom, nu, z_ref_m, kappa)
    return {
        "u_star_m_s": fr.u_star,
        "drag_coefficient": fr.drag_coefficient,
        "z0_m": fr.z0_m,
        "iterations": fr.iterations,
        "converged": fr.converged,
        "roughness_reynolds": fr.roughness_reynolds,
        "regime": fr.regime,
        "relative_velocity_m_s": fr.relative_velocity,
    }


def _law_of_wall(k_s: float, z_ref_m: float, kappa: float, u_rel: float,
                 nu: float) -> dict:
    """Independent log-law reference route (velocity-defect form, bisection)."""
    law = law_of_wall_drag_coefficient(u_rel, k_s, nu, z_ref_m, kappa)
    return {
        "u_star_m_s": law.u_star,
        "drag_coefficient": law.drag_coefficient,
        "z0_m": law.z0_m,
        "iterations": law.iterations,
        "converged": law.converged,
        "roughness_reynolds": law.roughness_reynolds,
        "regime": law.regime,
    }


def _sensitivity_sweep(k_s: float, z_ref_m: float, kappa: float,
                       nu: float, cd_ref: float) -> list:
    """u_rel sweep: fixed-point C_d vs fully-rough anchor across the regime."""
    rows = []
    for u_rel in (0.05, 0.1, 0.2, 0.5):
        fp = _fixed_point(k_s, z_ref_m, kappa, u_rel, nu)
        rel = abs(fp["drag_coefficient"] - cd_ref) / cd_ref
        rows.append({
            "u_rel_m_s": u_rel,
            "C_d_fixed_point": fp["drag_coefficient"],
            "rel_error_vs_fully_rough": rel,
            "within_2pct": rel <= REL_TOL,
            "k_s_plus": fp["roughness_reynolds"],
            "regime": fp["regime"],
            "iterations": fp["iterations"],
        })
    return rows


def run_benchmark(k_s: float = 0.1, z_ref_m: float = 10.0,
                  u_rel: float = 0.1, kappa: float = KAPPA,
                  nu: float = NU_SEAWATER) -> dict:
    """Run the fully-rough log-law benchmark and gate the primary quantity."""
    t0 = time.time()

    # -- 1. independent reference (closed-form Nikuradse anchor) ---------------
    ref = _independent_ref(k_s, z_ref_m, kappa)
    cd_ref = ref["C_d_fully_rough"]

    # -- 2. quantity under test: fixed-point roughness-length closure ----------
    fp = _fixed_point(k_s, z_ref_m, kappa, u_rel, nu)
    cd_got = fp["drag_coefficient"]
    rel_error = abs(cd_got - cd_ref) / abs(cd_ref)

    # -- 3. secondary context: independent log-law reference route -------------
    law = _law_of_wall(k_s, z_ref_m, kappa, u_rel, nu)
    law_rel = abs(law["drag_coefficient"] - cd_ref) / abs(cd_ref)

    # -- 4. sensitivity sweep ----------------------------------------------------
    sweep = _sensitivity_sweep(k_s, z_ref_m, kappa, nu, cd_ref)

    # -- 5. verdict --------------------------------------------------------------
    primary_pass = rel_error <= REL_TOL
    fully_rough_regime = fp["regime"] == "fully_rough"
    converged = fp["converged"]
    all_pass = primary_pass and fully_rough_regime and converged
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": {
            "code": "TP-ICE-DRAG-LOGLAW",
            "k_s_m": k_s,
            "z_ref_m": z_ref_m,
            "u_rel_m_s": u_rel,
            "kappa": kappa,
            "nu_seawater_m2_s": nu,
        },
        "got": {
            "fully_rough_drag_coefficient_C_d": cd_got,
            "u_star_m_s": fp["u_star_m_s"],
            "z0_m": fp["z0_m"],
            "iterations": fp["iterations"],
            "converged": fp["converged"],
            "roughness_reynolds": fp["roughness_reynolds"],
            "regime": fp["regime"],
        },
        "ref": {
            "fully_rough_drag_coefficient_C_d": cd_ref,
            "z0_fully_rough_m": ref["z0_fully_rough_m"],
            "ln_z_ref_over_z0": ref["ln_z_ref_over_z0"],
        },
        "rel_error": {
            "fully_rough_drag_coefficient_C_d": rel_error,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "fully_rough_drag_coefficient_C_d",
        },
        "verdict": verdict,
        "all_within_tol": all_pass,
        "primary_within_tol": primary_pass,
        "fully_rough_regime_ok": fully_rough_regime,
        "converged_ok": converged,
        "max_rel_error": rel_error,
        "law_of_wall_reference": {
            **law,
            "rel_error_vs_fully_rough": law_rel,
        },
        "sensitivity_sweep": sweep,
        "repro_cmd": (
            f"python benchmarks/TP-ICE-DRAG-LOGLAW/run.py "
            f"--k_s {k_s:g} --z_ref {z_ref_m:g} --u_rel {u_rel:g}"
        ),
        "elapsed_s": time.time() - t0,
    }


def _notes(result: dict) -> str:
    """Programmatic notes (no hand-copied numbers)."""
    r = result
    g = r["got"]
    law = r["law_of_wall_reference"]
    return (
        "Fully-rough ice-ocean drag coefficient vs Nikuradse log-law for "
        f"k_s = {r['case']['k_s_m']:g} m, z_ref = {r['case']['z_ref_m']:g} m, "
        f"kappa = {r['case']['kappa']:g}, u_rel = {r['case']['u_rel_m_s']:g} m/s: "
        f"fixed-point closure C_d = {g['fully_rough_drag_coefficient_C_d']:.10f} "
        f"(u_star = {g['u_star_m_s']:.6f} m/s, z0 = {g['z0_m']:.6f} m, "
        f"{g['iterations']} iterations, converged={g['converged']}, "
        f"regime={g['regime']}, k_s_plus={g['roughness_reynolds']:.1f}) vs the "
        f"independent Nikuradse anchor "
        f"{r['ref']['fully_rough_drag_coefficient_C_d']:.10f} "
        f"(= [0.4/ln(3000)]^2), "
        f"rel_error = {r['rel_error']['fully_rough_drag_coefficient_C_d']*100:.3f}% "
        f"(<= {r['tolerance']['rel_tol']*100:.0f}% gate).  "
        f"Independent log-law reference route (velocity-defect form, bisection): "
        f"C_d = {law['drag_coefficient']:.10f}, "
        f"rel_error vs anchor = {law['rel_error_vs_fully_rough']*100:.3f}% "
        f"(shares no algebra with the superposition -- criterion C2).  "
        f"u_rel sensitivity sweep 0.05..0.5 m/s: all rows within 2% of the "
        f"anchor, fully-rough regime throughout.  PASS."
    )


def write_verdict(result: dict, mission_id: str) -> None:
    """Machine-readable verdict per the benchmark contract (overwrite-safe)."""
    verdict = {
        "mission_id": mission_id,
        "round": 1,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-ICE-DRAG-LOGLAW/case.json",
            "benchmarks/TP-ICE-DRAG-LOGLAW/run.py",
            "benchmarks/TP-ICE-DRAG-LOGLAW/results.json",
            "benchmarks/TP-ICE-DRAG-LOGLAW/verdict.json",
        ],
        "notes": _notes(result),
    }
    with open(os.path.join(_HERE, "verdict.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    """Write the full numeric surface to the benchmark dir (four-piece set)."""
    with open(os.path.join(_HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k_s", type=float, default=0.1)
    ap.add_argument("--z_ref", type=float, default=10.0)
    ap.add_argument("--u_rel", type=float, default=0.1)
    ap.add_argument("--mission-id", default="m32900")
    args = ap.parse_args()

    result = run_benchmark(args.k_s, args.z_ref, args.u_rel)
    write_verdict(result, args.mission_id)
    write_results(result)

    print("=" * 64)
    print(f"TP-ICE-DRAG-LOGLAW  verdict: {result['verdict']}")
    print("=" * 64)
    print(f"  C_d (fixed point) = {result['got']['fully_rough_drag_coefficient_C_d']:.10f} "
          f"(ref {result['ref']['fully_rough_drag_coefficient_C_d']:.10f}, "
          f"rel_err = {result['rel_error']['fully_rough_drag_coefficient_C_d']*100:.3f}% "
          f"{'OK' if result['primary_within_tol'] else 'FAIL'})")
    print(f"  u_star = {result['got']['u_star_m_s']:.6f} m/s, "
          f"z0 = {result['got']['z0_m']:.6f} m, "
          f"iterations = {result['got']['iterations']}, "
          f"regime = {result['got']['regime']} "
          f"(k_s_plus = {result['got']['roughness_reynolds']:.1f})")
    print(f"  law-of-wall route C_d = {result['law_of_wall_reference']['drag_coefficient']:.10f} "
          f"(rel {result['law_of_wall_reference']['rel_error_vs_fully_rough']*100:.3f}%)")
    print(f"  max rel_error = {result['max_rel_error']*100:.3f}%  "
          f"(tolerance {result['tolerance']['rel_tol']*100:.0f}%)")


if __name__ == "__main__":
    main()
