"""TP-FUELCELL-NERNST benchmark: PEM fuel cell Nernst reversible voltage vs
exact thermodynamic standard potential.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
PEMFC capability ``tensorphysics.fuel_cell.nernst_voltage`` reproduces the
standard reversible (Nernst) voltage

    E = E0(T) + (R T / 2F) ln( (P_H2/P0) sqrt(P_O2/P0) ),   P0 = 101325 Pa

at the standard state T = 298.15 K, P_H2 = P_O2 = 101325 Pa, where the Nernst
activity term vanishes and E must equal the standard thermodynamic potential
E0 = 1.229 V (LHV basis).

Reference value (re-verified 2026-12-18, see case.json ``ref_recheck``):
E0 = 1.229 V at 25 degC, 1 atm — Larminie & Ellis (2003) *Fuel Cell Systems
Explained*, 2nd ed.; Barbir (2012) *PEM Fuel Cells: Theory and Practice*.
Independent recomputation from the standard Gibbs free energy of
H2 + 1/2 O2 -> H2O(l), dG0 = 237.13 kJ/mol (LHV basis):
E0 = dG0/(2F) = 1.22884 V, i.e. the rounded standard value 1.229 V is
confirmed (deviation 0.013 % << 0.1 % tolerance).

One-command reproduction::

    python benchmarks/TP-FUELCELL-NERNST/run.py

Writes ``benchmarks/TP-FUELCELL-NERNST/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-FUELCELL-NERNST/results.json`` (full numeric
surface) plus the comparison figure
``artifacts/TP-FUELCELL-NERNST/nernst_curve.png``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package over any installed copy
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.fuel_cell import (  # noqa: E402
    FARADAY_CONSTANT,
    PEMFCParameters,
    UNIVERSAL_GAS_CONSTANT,
    nernst_voltage,
)

BENCH = _ROOT / "benchmarks" / "TP-FUELCELL-NERNST"
ART = _ROOT / "artifacts" / "TP-FUELCELL-NERNST"
P0 = 101325.0  # Pa, standard-state pressure used by the implementation


def main() -> int:
    t0 = time.time()
    case = json.loads((BENCH / "case.json").read_text())
    p = case["params"]
    T = float(p["T_K"])
    P_H2 = float(p["P_H2_Pa"])
    P_O2 = float(p["P_O2_Pa"])
    ref = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])
    qty = case["tolerance"]["quantity"]

    # ---- primary quantity: Nernst voltage at the standard state ----------
    params = PEMFCParameters(T_operating=T, P_H2=P_H2, P_O2=P_O2)
    E = nernst_voltage(params)
    rel_error = abs(E - ref) / abs(ref)
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    # ---- independent recomputation of the reference (zero hand-copy) -----
    # E0 from standard Gibbs free energy (LHV basis, 25 degC)
    dG0 = 237.13e3  # J/mol
    E0_from_dG = dG0 / (2.0 * FARADAY_CONSTANT)
    # Nernst term recomputed independently from the case parameters
    nernst_term_indep = (UNIVERSAL_GAS_CONSTANT * T) / (2.0 * FARADAY_CONSTANT) * math.log(
        (P_H2 / P0) * math.sqrt(P_O2 / P0)
    )
    E_indep = E0_from_dG + nernst_term_indep

    # ---- sensitivity 1: temperature sweep at unit pressure ----------------
    # expected: E(T) = 1.229 - 0.85e-3 (T - 298.15)  (Larminie & Ellis slope)
    T_grid = [273.15 + 10.0 * k for k in range(11)]  # 273.15 .. 373.15 K
    T_sweep = []
    for Tk in T_grid:
        pk = PEMFCParameters(T_operating=Tk, P_H2=P0, P_O2=P0)
        Ek = nernst_voltage(pk)
        E_expect = 1.229 - 0.85e-3 * (Tk - 298.15)
        T_sweep.append({
            "T_K": Tk,
            "E_V": Ek,
            "E_expected_V": E_expect,
            "rel_error": abs(Ek - E_expect) / abs(E_expect),
        })
    T_slope = (T_sweep[-1]["E_V"] - T_sweep[0]["E_V"]) / (T_sweep[-1]["T_K"] - T_sweep[0]["T_K"])

    # ---- sensitivity 2: hydrogen pressure sweep at P_O2 = 1 atm -----------
    # expected: E(P) = E0 + (RT/2F) ln(P_H2/P0)
    P_grid = [P0 * f for f in (0.25, 0.5, 1.0, 2.0, 4.0)]
    P_sweep = []
    for Pk in P_grid:
        pk = PEMFCParameters(T_operating=T, P_H2=Pk, P_O2=P0)
        Ek = nernst_voltage(pk)
        E_expect = 1.229 + (UNIVERSAL_GAS_CONSTANT * T) / (2.0 * FARADAY_CONSTANT) * math.log(Pk / P0)
        P_sweep.append({
            "P_H2_Pa": Pk,
            "E_V": Ek,
            "E_expected_V": E_expect,
            "rel_error": abs(Ek - E_expect) / abs(E_expect),
        })

    # ---- figure ------------------------------------------------------------
    ART.mkdir(parents=True, exist_ok=True)
    fig_path = ART / "nernst_curve.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        Ts = [r["T_K"] for r in T_sweep]
        Es = [r["E_V"] for r in T_sweep]
        ax1.plot(Ts, Es, "o-", color="tab:blue", label="TensorPhysics nernst_voltage")
        ax1.axhline(ref, color="tab:red", ls="--", lw=1.2, label=f"ref E0 = {ref} V (25 degC)")
        ax1.plot([298.15], [E], "s", color="tab:green", ms=9, zorder=5,
                 label=f"benchmark point E = {E:.6f} V")
        ax1.set_xlabel("T (K)")
        ax1.set_ylabel("E (V)")
        ax1.set_title(f"Nernst voltage vs T (P_H2 = P_O2 = 1 atm)\nslope = {T_slope * 1e3:.3f} mV/K (expected -0.85)")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        Ps = [r["P_H2_Pa"] / P0 for r in P_sweep]
        Es2 = [r["E_V"] for r in P_sweep]
        ax2.plot(Ps, Es2, "o-", color="tab:blue", label="TensorPhysics nernst_voltage")
        ax2.axhline(ref, color="tab:red", ls="--", lw=1.2, label=f"ref E0 = {ref} V")
        ax2.plot([1.0], [E], "s", color="tab:green", ms=9, zorder=5,
                 label=f"benchmark point E = {E:.6f} V")
        ax2.set_xlabel("P_H2 / P0 (P_O2 = 1 atm)")
        ax2.set_ylabel("E (V)")
        ax2.set_title("Nernst voltage vs H2 pressure (T = 298.15 K)")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        figure_ok = True
    except Exception as exc:  # figure is a report aid, not the verdict path
        figure_ok = False
        fig_note = f"figure generation failed: {exc!r}"

    # ---- results (zero hand-copy: every number below is computed) ----------
    results = {
        "code": case["code"],
        "mission_id": "m33140",
        "round": 1,
        "params": p,
        "ref_V": ref,
        "got_V": E,
        "rel_error": rel_error,
        "rel_tol": rel_tol,
        "verdict": verdict,
        "independent_recheck": {
            "E0_from_dG_LHV_V": E0_from_dG,
            "E_independent_V": E_indep,
            "rel_error_vs_design_ref": abs(E_indep - ref) / abs(ref),
            "note": "E0 = dG0/(2F) with dG0 = 237.13 kJ/mol (LHV, 25 degC); Nernst term recomputed from case params",
        },
        "sensitivity_T_sweep": T_sweep,
        "sensitivity_T_slope_mV_per_K": T_slope * 1e3,
        "sensitivity_T_slope_expected_mV_per_K": -0.85,
        "sensitivity_P_sweep": P_sweep,
        "max_rel_error_T_sweep": max(r["rel_error"] for r in T_sweep),
        "max_rel_error_P_sweep": max(r["rel_error"] for r in P_sweep),
        "wall_time_s": time.time() - t0,
        "figure": str(fig_path) if figure_ok else None,
        "figure_note": None if figure_ok else fig_note,
    }
    (ART / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # ---- verdict -----------------------------------------------------------
    notes = (
        f"Reference re-verified (step 0): E0 = 1.229 V at 25 degC, 1 atm is the standard "
        f"reversible potential (LHV basis) per Larminie & Ellis (2003) and Barbir (2012); "
        f"independent recomputation from dG0 = 237.13 kJ/mol gives E0 = {E0_from_dG:.5f} V "
        f"(rel dev {abs(E0_from_dG - ref) / ref:.2e} << 1e-3), design value kept. "
        f"Implementation under test: tensorphysics.fuel_cell.nernst_voltage. "
        f"At T = 298.15 K, P_H2 = P_O2 = 101325 Pa the Nernst activity term is exactly 0, "
        f"so E = {E:.6f} V vs ref {ref} V, rel_error = {rel_error:.2e} <= rel_tol = {rel_tol}. "
        f"Sensitivity 1 (T sweep 273.15-373.15 K at 1 atm): slope = {T_slope * 1e3:.4f} mV/K "
        f"vs expected -0.85 mV/K, max rel_error = {results['max_rel_error_T_sweep']:.2e}. "
        f"Sensitivity 2 (P_H2 sweep 0.25-4 atm at 298.15 K): max rel_error vs independent "
        f"Nernst recomputation = {results['max_rel_error_P_sweep']:.2e}. "
        f"{'PASS' if verdict == 'PASS' else 'FAIL'}."
    )
    verdict_doc = {
        "mission_id": "m33140",
        "round": 1,
        "verdict": verdict,
        "ref": {qty: ref},
        "got": {qty: E},
        "rel_error": {qty: rel_error},
        "tolerance": case["tolerance"],
        "repro_cmd": "python benchmarks/TP-FUELCELL-NERNST/run.py",
        "artifacts": [
            "benchmarks/TP-FUELCELL-NERNST/case.json",
            "benchmarks/TP-FUELCELL-NERNST/run.py",
            "benchmarks/TP-FUELCELL-NERNST/verdict.json",
            "artifacts/TP-FUELCELL-NERNST/results.json",
            "artifacts/TP-FUELCELL-NERNST/nernst_curve.png",
        ],
        "notes": notes,
    }
    (BENCH / "verdict.json").write_text(json.dumps(verdict_doc, indent=2) + "\n")

    print(f"{verdict} {qty} = {E:.6f} V vs ref {ref} V, rel_error = {rel_error:.2e} (tol {rel_tol})")
    print(f"artifacts: {ART / 'results.json'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
