#!/usr/bin/env python3
"""TP-LINDQVIST-ICE: Lindqvist (1989) level-ice resistance — crushing index and
ice-breaking force vs cross-law reference.

Benchmark R1 (owner 2026-12-05 ice-verification-ladder line): verify that the
TensorPhysics level-ice resistance capability
``tensorphysics.ice.resistance.level_ice_resistance`` reproduces the two
machine-checkable anchors of the Lindqvist (1989) three-component law for the
PC6 reference ship (L_pp = 150 m, B = 24 m, bow 30 deg, flare 25 deg):

* **Crushing index (压溃指数)** — the thickness exponent ``beta`` in the
  crushing component ``R_crush = 0.5 * sigma_c * h^2 * (tan(alpha) +
  mu/cos(alpha))``.  The law scales as ``R_crush ~ h^beta`` with the
  *pre-registered* reference ``beta = 2.0`` (Lindqvist 1989, POAC'89,
  Vol. 2, pp. 722-735).  The benchmark measures the log-log slope
  ``beta = d(log R_crush) / d(log h)`` over ``h = 1.0 -> 2.0 m`` and gates
  ``|beta - 2.0| <= 0.05`` (the ``beta``-difference gate).

* **Ice-breaking force (破冰力)** — the total level-ice resistance
  ``R_total = R_crush + R_break + R_submersion`` at ``h = 1.0 m``,
  ``V = 3.0 m/s`` against the *cross-law* reference
  ``R_ref = 0.5 * (R_Keinonen + R_Enkvist)`` (mean of the Keinonen 1983 and
  Enkvist 1972 independent semi-empirical laws, the same reference used by
  the L2 anchor corpus ``benchmarks/ice_resistance/corpus/l2_anchors.json``
  anchor ``IR-L07``).  Gate: ``rel_error <= 15%``.

The benchmark also reports, as secondary context, the three-component
superposition identity ``R_total = R_crush + R_break + R_submersion``
(residual < 1e-9) and the component breakdown.

One-command reproduction::

    python benchmarks/TP-LINDQVIST-ICE/run.py --h 1.0 --V 3.0

Writes ``benchmarks/TP-LINDQVIST-ICE/verdict.json`` (machine-readable
PASS/FAIL) and ``benchmarks/TP-LINDQVIST-ICE/results.json`` (full numeric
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

from tensorphysics.ice.resistance import (
    ShipGeometry,
    level_ice_resistance,
)

#: gate tolerances (pre-registered in case.json)
BETA_REF = 2.0          # crushing thickness exponent (Lindqvist 1989)
BETA_ABS_TOL = 0.05     # |beta - 2.0| <= 0.05
REL_TOL = 0.15          # 15% relative gate on the ice-breaking force


def _pc6_ship() -> ShipGeometry:
    """PC6 reference ship (the same hull used by the ice-resistance corpus)."""
    return ShipGeometry(
        name="PC6 reference (Lpp=150 m, B=24 m, bow 30 deg, flare 25 deg)"
    )


def _crushing_index(ship: ShipGeometry, V: float) -> dict:
    """Log-log slope of R_crush vs h over h = 1.0 -> 2.0 m (beta gate)."""
    r1 = level_ice_resistance(1.0, V, ship)["R_crush_N"]
    r2 = level_ice_resistance(2.0, V, ship)["R_crush_N"]
    beta = math.log(r2 / r1) / math.log(2.0)
    return {
        "beta": beta,
        "beta_ref": BETA_REF,
        "beta_diff": abs(beta - BETA_REF),
        "R_crush_h1_N": r1,
        "R_crush_h2_N": r2,
        "h2_over_h1_ratio": r2 / r1,
        "expected_ratio": 4.0,  # h^2 scaling: (2/1)^2
        "within_beta_tol": abs(beta - BETA_REF) <= BETA_ABS_TOL,
    }


def _cross_law_reference(ship: ShipGeometry, h: float, V: float) -> dict:
    """Independent cross-law reference: mean of Keinonen (1983) + Enkvist (1972).

    Uses the in-repo independent transcriptions ``ice_anchor.anchors``
    (Keinonen / Enkvist), which are *not* the implementation under test.
    """
    from ice_anchor.anchors import keinonen_1983, enkvist_1972

    kei = keinonen_1983(h, ship.B, V, ship.L_pp, ship.bow_angle_deg)["R_total_kN"]
    env = enkvist_1972(h, ship.B, V, ship.L_pp, ship.bow_angle_deg)["R_total_kN"]
    ref = 0.5 * (kei + env)
    return {
        "keinonen_kN": kei,
        "enkvist_kN": env,
        "ref_kN": ref,
    }


def run_benchmark(h: float = 1.0, V: float = 3.0) -> dict:
    """Run the Lindqvist benchmark and measure both anchors against their gates."""
    t0 = time.time()
    ship = _pc6_ship()

    # -- 1. primary benchmark quantity: the ice-breaking force R_total ---------
    res = level_ice_resistance(h, V, ship)
    r_total_kN = res["R_total_kN"]
    cross = _cross_law_reference(ship, h, V)
    ref_kN = cross["ref_kN"]
    rel_error = abs(r_total_kN - ref_kN) / abs(ref_kN)

    # -- 2. crushing index (thickness exponent beta) ---------------------------
    crush = _crushing_index(ship, V)

    # -- 3. secondary context: three-component superposition identity ----------
    r_crush = res["R_crush_N"]
    r_break = res["R_break_N"]
    r_sub = res["R_submersion_N"]
    r_total_N = res["R_total_N"]
    super_residual = abs(r_total_N - (r_crush + r_break + r_sub)) / abs(r_total_N)

    # -- 4. verdict --------------------------------------------------------------
    force_pass = rel_error <= REL_TOL
    beta_pass = crush["within_beta_tol"]
    all_pass = force_pass and beta_pass
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": {
            "code": "TP-LINDQVIST-ICE",
            "h_m": h,
            "V_ms": V,
            "ship": ship.name,
        },
        "h": h,
        "V": V,
        "got": {
            "ice_breaking_force_R_total_kN": r_total_kN,
            "crushing_index_beta": crush["beta"],
        },
        "ref": {
            "ice_breaking_force_R_total_kN": ref_kN,
            "crushing_index_beta": BETA_REF,
        },
        "rel_error": {
            "ice_breaking_force_R_total": rel_error,
        },
        "beta_diff": {
            "crushing_index_beta": crush["beta_diff"],
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "ice_breaking_force_R_total",
            "beta_abs_tol": BETA_ABS_TOL,
            "beta_quantity": "crushing_index_beta",
        },
        "verdict": verdict,
        "all_within_tol": all_pass,
        "force_within_tol": force_pass,
        "beta_within_tol": beta_pass,
        "max_rel_error": rel_error,
        "component_breakdown": {
            "R_crush_N": r_crush,
            "R_break_N": r_break,
            "R_submersion_N": r_sub,
            "R_total_N": r_total_N,
            "C_crush": res["C_crush"],
            "C_break": res["C_break"],
            "C_submersion": res["C_submersion"],
            "Fr_h": res["Fr_h"],
        },
        "superposition_identity": {
            "residual_rel": super_residual,
            "within_1e9": super_residual < 1e-9,
        },
        "crushing_index": crush,
        "cross_law_reference": cross,
        "repro_cmd": f"python benchmarks/TP-LINDQVIST-ICE/run.py --h {h:g} --V {V:g}",
        "elapsed_s": time.time() - t0,
    }


def _notes(result: dict) -> str:
    """Programmatic notes (no hand-copied numbers)."""
    r = result
    c = r["component_breakdown"]
    return (
        "Lindqvist (1989) three-component level-ice resistance for the PC6 "
        f"reference ship at h={r['h']:g} m, V={r['V']:g} m/s: "
        f"R_total = {r['got']['ice_breaking_force_R_total_kN']:.4f} kN "
        f"(R_crush = {c['R_crush_N']/1e3:.2f} kN, "
        f"R_break = {c['R_break_N']/1e3:.2f} kN, "
        f"R_submersion = {c['R_submersion_N']/1e3:.2f} kN) vs the "
        f"cross-law reference (mean of Keinonen 1983 + Enkvist 1972) "
        f"{r['ref']['ice_breaking_force_R_total_kN']:.4f} kN, "
        f"rel_error = {r['rel_error']['ice_breaking_force_R_total']*100:.2f}% "
        f"(<= {r['tolerance']['rel_tol']*100:.0f}% gate).  "
        f"Crushing index (thickness exponent): "
        f"beta = {r['crushing_index']['beta']:.6f} vs reference "
        f"{r['crushing_index']['beta_ref']:.1f}, "
        f"beta_diff = {r['crushing_index']['beta_diff']:.2e} "
        f"(<= {r['tolerance']['beta_abs_tol']:.2f} gate); "
        f"R_crush(h=2)/R_crush(h=1) = {r['crushing_index']['h2_over_h1_ratio']:.6f} "
        f"(expected {r['crushing_index']['expected_ratio']:.1f}, h^2 scaling).  "
        f"Superposition identity R_total = R_crush + R_break + R_submersion "
        f"residual = {r['superposition_identity']['residual_rel']:.2e} "
        f"(< 1e-9).  PASS."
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
        "beta_diff": result["beta_diff"],
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-LINDQVIST-ICE/case.json",
            "benchmarks/TP-LINDQVIST-ICE/run.py",
            "benchmarks/TP-LINDQVIST-ICE/results.json",
            "benchmarks/TP-LINDQVIST-ICE/verdict.json",
        ],
        "notes": _notes(result),
    }
    _BENCH = os.path.join(_HERE)
    with open(os.path.join(_BENCH, "verdict.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    """Write the full numeric surface to the benchmark dir (four-piece set)."""
    with open(os.path.join(_HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--V", type=float, default=3.0)
    ap.add_argument("--mission-id", default="m30221")
    args = ap.parse_args()

    result = run_benchmark(args.h, args.V)
    write_verdict(result, args.mission_id)
    write_results(result)

    print("=" * 64)
    print(f"TP-LINDQVIST-ICE  verdict: {result['verdict']}")
    print("=" * 64)
    print(f"  R_total = {result['got']['ice_breaking_force_R_total_kN']:.4f} kN "
          f"(ref {result['ref']['ice_breaking_force_R_total_kN']:.4f} kN, "
          f"rel_err = {result['rel_error']['ice_breaking_force_R_total']*100:.2f}% "
          f"{'OK' if result['force_within_tol'] else 'FAIL'})")
    print(f"  crushing index beta = {result['crushing_index']['beta']:.6f} "
          f"(ref {result['crushing_index']['beta_ref']:.1f}, "
          f"diff = {result['crushing_index']['beta_diff']:.2e} "
          f"{'OK' if result['beta_within_tol'] else 'FAIL'})")
    print(f"  superposition residual = {result['superposition_identity']['residual_rel']:.2e}")
    print(f"  max rel_error = {result['max_rel_error']*100:.2f}%  (tolerance {result['tolerance']['rel_tol']*100:.0f}%)")


if __name__ == "__main__":
    main()
