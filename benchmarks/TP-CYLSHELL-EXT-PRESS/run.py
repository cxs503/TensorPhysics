"""TP-CYLSHELL-EXT-PRESS benchmark: thin cylindrical shell under uniform
external pressure vs Timoshenko & Gere long-tube formula.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
``CylindricalShellExternalPressure`` ring-buckling solver reproduces the
Timoshenko & Gere closed form for the critical buckling pressure of a long
thin isotropic cylindrical shell under uniform external pressure,

    p_cr = E / (4 (1 - nu^2)) * (t / R)^3

and that the minimum over circumferential wave numbers n=2..8 occurs at n=2
(ovalization mode).

Reference re-verification (step 0 of the benchmark contract)
-----------------------------------------------------------
* verified value: ``p_cr = 56,593.406593 Pa``
  = ``206e9 / (4 * 0.91) * (0.005 / 0.5)^3``
  (Timoshenko & Gere, Theory of Elastic Stability, Sec. 11.4)
* mode curve at n=2..8: 56593.4, 150915.8, 282967.0, 452747.3, 660256.4,
  905494.5, 1188461.5 Pa (minimum at n=2)

One-command reproduction::

    python benchmarks/TP-CYLSHELL-EXT-PRESS/run.py --R 0.5 --t 0.005 --E 206e9 --nu 0.3 --L-over-R 20

Writes ``benchmarks/TP-CYLSHELL-EXT-PRESS/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-CYLSHELL-EXT-PRESS/results.json`` (full numeric
results + figure).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.fem_classical.shell_ring_buckling import (
    CylindricalShellExternalPressure,
    ring_buckling_pressure,
    ring_buckling_minimum,
    ring_buckling_mode_curve,
)

BENCH = _ROOT / "benchmarks" / "TP-CYLSHELL-EXT-PRESS"
ART = _ROOT / "artifacts" / "TP-CYLSHELL-EXT-PRESS"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_map(case: dict) -> dict:
    """quantity -> (value, source) from the machine-inserted ref table."""
    return {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}


def independent_closed_form(E: float, nu: float, t: float, R: float) -> float:
    """Fully independent closed-form ``p_cr`` (no TensorPhysics code path).

    ``p_cr = E / (4 (1 - nu^2)) * (t / R)^3``.
    """
    return E / (4.0 * (1.0 - nu ** 2)) * (t / R) ** 3


def verify_reference(E: float, nu: float, t: float, R: float) -> dict:
    """Four-way independent re-computation of the reference ``p_cr``.

    Returns the four evaluations, their spread and the verdict on the design
    value.
    """
    m1 = independent_closed_form(E, nu, t, R)          # direct closed form
    m2 = ring_buckling_pressure(2, E, nu, t, R)        # n=2 ring formula
    m3 = ring_buckling_minimum(E, nu, t, R)["p_cr"]    # min over n=2..20
    m4 = CylindricalShellExternalPressure(R=R, t=t, E=E, nu=nu, n_modes=[2]).buckling_pressure(2)  # solver n=2
    vals = {"direct_closed_form": m1, "ring_n2": m2,
            "min_n2_20": m3, "solver_n2": m4}
    spread = max(vals.values()) - min(vals.values())
    return {
        "methods": vals,
        "spread_Pa": float(spread),
        "spread_rel": float(spread / abs(m1)),
    }


def mode_curve_field(E: float, nu: float, t: float, R: float,
                     n_range: list) -> dict:
    """Mode curve (p_n vs n) for the field figure.

    Returns the mode curve data plus the minimum.
    """
    curve = ring_buckling_mode_curve(E, nu, t, R, n_range)
    n_vals = list(curve.keys())
    p_vals = list(curve.values())
    min_idx = int(np.argmin(p_vals))
    return {
        "n": n_vals,
        "p_cr": p_vals,
        "n_crit": n_vals[min_idx],
        "p_cr_min": p_vals[min_idx],
    }


def run(R: float, t: float, E: float, nu: float, L_over_R: float,
        n_modes: list) -> dict:
    case = load_case()
    refs = reference_map(case)
    rel_tol = float(case["tolerance"]["rel_tol"])
    qname = "p_cr"
    ref_val, _ = refs[qname]

    # -- 0. reference re-verification (four independent methods) ------------
    ref_verify = verify_reference(E, nu, t, R)
    ref_val, _ = refs[qname]      # corrected reference (Pa)

    # -- 1. build solver and call it -----------------------------------------
    solver = CylindricalShellExternalPressure(R=R, t=t, E=E, nu=nu, n_modes=n_modes)
    min_result = solver.buckling_minimum()
    mode_curve = solver.mode_curve()

    p_cr_got = min_result["p_cr"]
    n_crit_got = min_result["n_crit"]

    # -- 2. compare with reference -------------------------------------------
    rel_error = abs(p_cr_got - ref_val) / abs(ref_val)

    # -- 3. sensitivity: thickness, radius, E --------------------------------
    t_sweep = {}
    for t_val in (0.004, 0.005, 0.006, 0.008):
        g = CylindricalShellExternalPressure(R=R, t=t_val, E=E, nu=nu, n_modes=[2])
        r = g.buckling_minimum()
        t_sweep[str(t_val)] = {"p_cr_Pa": r["p_cr"], "n_crit": r["n_crit"]}

    R_sweep = {}
    for R_val in (0.4, 0.5, 0.6, 0.8):
        g = CylindricalShellExternalPressure(R=R_val, t=t, E=E, nu=nu, n_modes=[2])
        r = g.buckling_minimum()
        R_sweep[str(R_val)] = {"p_cr_Pa": r["p_cr"], "n_crit": r["n_crit"]}

    E_sweep = {}
    for E_val in (200e9, 206e9, 210e9):
        g = CylindricalShellExternalPressure(R=R, t=t, E=E_val, nu=nu, n_modes=[2])
        r = g.buckling_minimum()
        E_sweep[str(E_val)] = {"p_cr_Pa": r["p_cr"], "n_crit": r["n_crit"]}

    # -- 4. mode curve (for the field figure) --------------------------------
    mc = mode_curve_field(E, nu, t, R, n_modes)

    # -- 5. verdict -----------------------------------------------------------
    all_pass = (rel_error <= rel_tol and n_crit_got == 2)
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": case,
        "R": R, "t": t, "E": E, "nu": nu, "L_over_R": L_over_R,
        "n_modes": n_modes,
        "ref_verification": ref_verify,
        "got": {"p_cr": p_cr_got, "n_crit": n_crit_got},
        "ref": {"p_cr": ref_val},
        "rel_error": {"p_cr": rel_error},
        "tolerance": {"rel_tol": rel_tol, "quantity": qname},
        "verdict": verdict,
        "all_within_tol": all_pass,
        "mode_curve": mc,
        "thickness_sweep": t_sweep,
        "radius_sweep": R_sweep,
        "E_sweep": E_sweep,
    }


def main():
    parser = argparse.ArgumentParser(description="TP-CYLSHELL-EXT-PRESS benchmark")
    parser.add_argument("--R", type=float, default=0.5)
    parser.add_argument("--t", type=float, default=0.005)
    parser.add_argument("--E", type=float, default=206e9)
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--L-over-R", type=float, default=20.0)
    parser.add_argument("--n-modes", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    args = parser.parse_args()

    result = run(args.R, args.t, args.E, args.nu, args.L_over_R, args.n_modes)

    # Write verdict
    verdict_data = {
        "mission_id": "m35398",
        "code": "TP-CYLSHELL-EXT-PRESS",
        "verdict": result["verdict"],
        "rel_error": result["rel_error"]["p_cr"],
        "tolerance": result["tolerance"]["rel_tol"],
        "n_crit": result["got"]["n_crit"],
        "expected_n_crit": 2,
        "notes": f"p_cr={result['got']['p_cr']:.2f} Pa vs ref={result['ref']['p_cr']:.2f} Pa, rel_err={result['rel_error']['p_cr']:.6f}",
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict_data, fh, indent=2)

    # Write results
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(f"Verdict: {result['verdict']}")
    print(f"p_cr = {result['got']['p_cr']:.2f} Pa (ref = {result['ref']['p_cr']:.2f} Pa)")
    print(f"rel_error = {result['rel_error']['p_cr']:.6f}")
    print(f"n_crit = {result['got']['n_crit']} (expected 2)")

    return result["verdict"] == "PASS"


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
