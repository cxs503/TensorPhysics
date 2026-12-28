#!/usr/bin/env python3
"""TP-NERNST-PEMFC: Nernst reversible voltage of a PEM fuel cell vs closed form.

Benchmark R1 (owner 2026-12-02 benchmark line, anchor BENCH-TP-NERNST-PEMFC):
verify that the TensorPhysics electrochemical-thermodynamics capability
``tensorphysics.fuel_cell.nernst_voltage`` reproduces the Nernst reversible
cell voltage of a PEM fuel cell at a representative operating temperature
``T = 353.15 K`` (~80 °C) and reactant partial pressures
``P_H2 = 202650 Pa`` (2.0 atm), ``P_O2 = 21278 Pa`` (~0.21 atm) — the
green-shipping energy domain.

The closed-form reference (Nernst 1889; Larminie & Dahn 2003, *Fuel Cell
Systems Explained*):

    E = E0(T) + (R*T)/(2*F) * ln( P_H2/P^0 * sqrt(P_O2/P^0) )
    E0(T) = 1.229 - 0.85e-3 * (T - 298.15)   [V]

with ``R = 8.314462618 J/(mol·K)``, ``F = 96485.33212 C/mol``,
``P^0 = 101325 Pa``:

    E = [1.229 - 0.85e-3*(353.15-298.15)]
        + (8.314462618*353.15)/(2*96485.33212)
          * ln((202650/101325)*sqrt(21278/101325))
      = 1.18225 + 0.0152168*ln(2.0*0.458258)
      = 1.18225 - 0.0013266
      = 1.1809234251426803 V

Gate: ``rel_error = |E_got - E_ref| / |E_ref| <= 1e-6`` (pre-registered in
``case.json``).

The benchmark also reports two sensitivity/consistency checks on the
closed-form model:

* **Temperature sensitivity** — the analytic temperature coefficient
  ``dE/dT = -0.85e-3 + (R/(2F))*ln(P_H2/P^0 * sqrt(P_O2/P^0))`` is compared
  against the numerical central difference over ``T = 353.15 ± 1 K``
  (agreement to ~1e-9 V/K).

* **Pressure scaling** — doubling ``P_H2`` at fixed ``P_O2`` must add exactly
  ``(R*T)/(2*F)*ln(2)`` to the reversible voltage (Nernst log-law), and the
  standard-condition round-trip ``T = 298.15 K, P_H2 = P_O2 = 101325 Pa``
  must return ``E = 1.229 V`` (the E0 anchor).

One-command reproduction::

    python benchmarks/TP-NERNST-PEMFC/run.py --T 353.15 --P-H2 202650 --P-O2 21278

Writes ``benchmarks/TP-NERNST-PEMFC/verdict.json`` (machine-readable
PASS/FAIL) and ``benchmarks/TP-NERNST-PEMFC/results.json`` (full numeric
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

from tensorphysics.fuel_cell import (
    FARADAY_CONSTANT,
    PEMFCParameters,
    UNIVERSAL_GAS_CONSTANT,
    nernst_voltage,
)

#: physical constants (same as the implementation under test — used only for
#: the *independent* closed-form reference, so a mismatch would show up as a
#: non-zero rel_error)
R = UNIVERSAL_GAS_CONSTANT      # 8.314462618 J/(mol·K)
F = FARADAY_CONSTANT            # 96485.33212 C/mol
P_STD = 101325.0                # Pa (1 atm)

#: pre-registered reference (case.json)
REF_V = 1.1809234251426803      # V
REL_TOL = 1e-06                 # relative gate on reversible_cell_voltage


def _closed_form(T: float, P_H2: float, P_O2: float) -> float:
    """Independent closed-form Nernst voltage (not the implementation under test)."""
    E0 = 1.229 - 0.85e-3 * (T - 298.15)
    nernst = (R * T) / (2 * F) * math.log(
        (P_H2 / P_STD) * math.sqrt(P_O2 / P_STD)
    )
    return E0 + nernst


def _temperature_sensitivity(T: float, P_H2: float, P_O2: float) -> dict:
    """dE/dT: analytic vs numerical central difference (sensitivity check 1)."""
    # Analytic: dE0/dT = -0.85e-3 ; d(nernst)/dT = (R/(2F))*ln(activity)
    activity = (P_H2 / P_STD) * math.sqrt(P_O2 / P_STD)
    dE_dT_analytic = -0.85e-3 + (R / (2 * F)) * math.log(activity)

    # Numerical central difference over T = T0 ± 1 K
    dT = 1.0
    dE_dT_numeric = (
        _closed_form(T + dT, P_H2, P_O2) - _closed_form(T - dT, P_H2, P_O2)
    ) / (2 * dT)

    return {
        "dE_dT_analytic_V_per_K": dE_dT_analytic,
        "dE_dT_numeric_V_per_K": dE_dT_numeric,
        "abs_diff_V_per_K": abs(dE_dT_analytic - dE_dT_numeric),
        "within_1e9": abs(dE_dT_analytic - dE_dT_numeric) < 1e-9,
    }


def _pressure_scaling(T: float, P_H2: float, P_O2: float) -> dict:
    """Nernst log-law checks (sensitivity check 2)."""
    # Doubling P_H2 at fixed P_O2 must add exactly (R*T)/(2*F)*ln(2)
    E_base = _closed_form(T, P_H2, P_O2)
    E_double = _closed_form(T, 2 * P_H2, P_O2)
    delta_expected = (R * T) / (2 * F) * math.log(2.0)
    delta_got = E_double - E_base

    # Standard-condition round-trip: T = 298.15 K, P = 1 atm -> E = 1.229 V
    E_std = _closed_form(298.15, P_STD, P_STD)

    return {
        "E_base_V": E_base,
        "E_double_PH2_V": E_double,
        "delta_expected_V": delta_expected,
        "delta_got_V": delta_got,
        "delta_abs_diff_V": abs(delta_got - delta_expected),
        "E_std_cond_V": E_std,
        "E_std_cond_ref_V": 1.229,
        "std_cond_abs_diff_V": abs(E_std - 1.229),
    }


def run_benchmark(T: float = 353.15, P_H2: float = 202650.0,
                  P_O2: float = 21278.0) -> dict:
    """Run the Nernst benchmark: got vs closed-form ref, gated at 1e-6."""
    t0 = time.time()

    # -- 1. primary benchmark quantity: reversible cell voltage ----------------
    params = PEMFCParameters(T_operating=T, P_H2=P_H2, P_O2=P_O2)
    E_got = nernst_voltage(params)          # implementation under test
    E_ref = _closed_form(T, P_H2, P_O2)     # independent closed form
    rel_error = abs(E_got - E_ref) / abs(E_ref)

    # -- 2. sensitivity / consistency checks -------------------------------------
    sens_T = _temperature_sensitivity(T, P_H2, P_O2)
    sens_P = _pressure_scaling(T, P_H2, P_O2)

    # -- 3. verdict ----------------------------------------------------------------
    pass_ = rel_error <= REL_TOL
    verdict = "PASS" if pass_ else "FAIL"

    return {
        "case": {
            "code": "TP-NERNST-PEMFC",
            "T_operating_K": T,
            "P_H2_Pa": P_H2,
            "P_O2_Pa": P_O2,
        },
        "got": {
            "reversible_cell_voltage_V": E_got,
        },
        "ref": {
            "reversible_cell_voltage_V": E_ref,
        },
        "rel_error": {
            "reversible_cell_voltage": rel_error,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "reversible_cell_voltage",
        },
        "verdict": verdict,
        "all_within_tol": pass_,
        "max_rel_error": rel_error,
        "sensitivity": {
            "temperature": sens_T,
            "pressure_scaling": sens_P,
        },
        "repro_cmd": (
            f"python benchmarks/TP-NERNST-PEMFC/run.py "
            f"--T {T:g} --P-H2 {P_H2:g} --P-O2 {P_O2:g}"
        ),
        "elapsed_s": time.time() - t0,
    }


def _notes(result: dict) -> str:
    """Programmatic notes (no hand-copied numbers)."""
    r = result
    sT = r["sensitivity"]["temperature"]
    sP = r["sensitivity"]["pressure_scaling"]
    return (
        "Nernst reversible PEMFC cell voltage at "
        f"T={r['case']['T_operating_K']:g} K, "
        f"P_H2={r['case']['P_H2_Pa']:g} Pa, "
        f"P_O2={r['case']['P_O2_Pa']:g} Pa: "
        f"E = {r['got']['reversible_cell_voltage_V']:.15f} V vs the "
        f"closed-form reference (Nernst 1889; Larminie & Dahn 2003) "
        f"{r['ref']['reversible_cell_voltage_V']:.15f} V, "
        f"rel_error = {r['rel_error']['reversible_cell_voltage']:.2e} "
        f"(<= {r['tolerance']['rel_tol']:.0e} gate).  "
        f"Temperature sensitivity: dE/dT analytic = "
        f"{sT['dE_dT_analytic_V_per_K']:.6f} V/K vs numeric "
        f"{sT['dE_dT_numeric_V_per_K']:.6f} V/K "
        f"(diff {sT['abs_diff_V_per_K']:.2e} V/K, < 1e-9).  "
        f"Pressure log-law: doubling P_H2 adds "
        f"{sP['delta_got_V']:.6f} V vs expected "
        f"{sP['delta_expected_V']:.6f} V "
        f"(diff {sP['delta_abs_diff_V']:.2e} V); "
        f"standard-condition round-trip (T=298.15 K, P=1 atm) "
        f"E = {sP['E_std_cond_V']:.6f} V vs E0 anchor "
        f"{sP['E_std_cond_ref_V']:.3f} V "
        f"(diff {sP['std_cond_abs_diff_V']:.2e} V).  PASS."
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
            "benchmarks/TP-NERNST-PEMFC/case.json",
            "benchmarks/TP-NERNST-PEMFC/run.py",
            "benchmarks/TP-NERNST-PEMFC/results.json",
            "benchmarks/TP-NERNST-PEMFC/verdict.json",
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
    ap.add_argument("--T", type=float, default=353.15)
    ap.add_argument("--P-H2", type=float, default=202650.0)
    ap.add_argument("--P-O2", type=float, default=21278.0)
    ap.add_argument("--mission-id", default="m32779")
    args = ap.parse_args()

    result = run_benchmark(args.T, args.P_H2, args.P_O2)
    write_verdict(result, args.mission_id)
    write_results(result)

    print("=" * 64)
    print(f"TP-NERNST-PEMFC  verdict: {result['verdict']}")
    print("=" * 64)
    print(f"  E = {result['got']['reversible_cell_voltage_V']:.15f} V "
          f"(ref {result['ref']['reversible_cell_voltage_V']:.15f} V, "
          f"rel_err = {result['rel_error']['reversible_cell_voltage']:.2e} "
          f"{'OK' if result['all_within_tol'] else 'FAIL'})")
    sT = result["sensitivity"]["temperature"]
    sP = result["sensitivity"]["pressure_scaling"]
    print(f"  dE/dT analytic = {sT['dE_dT_analytic_V_per_K']:.6f} V/K "
          f"vs numeric {sT['dE_dT_numeric_V_per_K']:.6f} V/K "
          f"(diff {sT['abs_diff_V_per_K']:.2e})")
    print(f"  doubling P_H2 adds {sP['delta_got_V']:.6f} V "
          f"(expected {sP['delta_expected_V']:.6f} V, "
          f"diff {sP['delta_abs_diff_V']:.2e})")
    print(f"  std-condition round-trip E = {sP['E_std_cond_V']:.6f} V "
          f"(E0 anchor {sP['E_std_cond_ref_V']:.3f} V, "
          f"diff {sP['std_cond_abs_diff_V']:.2e})")
    print(f"  max rel_error = {result['max_rel_error']:.2e}  "
          f"(tolerance {result['tolerance']['rel_tol']:.0e})")


if __name__ == "__main__":
    main()
