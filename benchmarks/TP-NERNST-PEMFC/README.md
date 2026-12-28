# TP-NERNST-PEMFC

Benchmark: Nernst reversible voltage of a PEM fuel cell vs the closed form
(electrochemical thermodynamics, green-shipping energy domain).

- **Case spec**: `case.json` (machine-readable parameters) + `spec.json`
  (TensorBench contract: benchmark / workload / metrics / acceptance.criteria)
- **One-key repro**: `python benchmarks/TP-NERNST-PEMFC/run.py --T 353.15 --P-H2 202650 --P-O2 21278`
- **Zero-hand-copy numbers**: `results.json` (all report/README numbers are
  injected from here), `verdict.json` (PASS/FAIL), `audit.json` (independent
  review record, mission m32783)
- **Regression test**: `tests/test_benchmark_tp_nernst_pemfc.py`
- **Run time**: < 1 s (single closed-form evaluation; no iteration, no HPC)

## Problem

The reversible (Nernst) cell voltage of a PEM fuel cell is the thermodynamic
ceiling of the cell: it is the open-circuit potential that would be obtained
with zero losses, and real-cell efficiency is measured against it. The
benchmark verifies that the TensorPhysics capability
`tensorphysics.fuel_cell.nernst_voltage` reproduces the closed-form Nernst
equation at a representative operating point.

## Parameters

| quantity | value | unit |
|---|---|---|
| T_operating | 353.15 | K |
| P_H2 | 202650.0 | Pa (2.0 atm) |
| P_O2 | 21278.0 | Pa (0.21 atm) |

## Reference value (with source)

| quantity | ref | unit | source |
|---|---|---|---|
| reversible_cell_voltage | 1.1809234251426803 | V | Nernst, W. (1889), *Physikalische Chemie*, 2nd ed. (Nernst equation); standard PEMFC reversible potential `E0(T) = 1.229 - 0.85e-3*(T-298.15)` V with the -0.85 mV/K temperature coefficient (Larminie & Dahn 2003, *Fuel Cell Systems Explained*) |

Closed-form locator (CODATA constants R = 8.314462618 J/mol/K,
F = 96485.33212 C/mol):

    E = [1.229 - 0.85e-3*(353.15-298.15)]
        + (8.314462618*353.15)/(2*96485.33212) * ln((202650/101325)*sqrt(21278/101325))
      = 1.18225 + 0.0152168*ln(2.0*0.458258)
      = 1.18225 - 0.0013266
      = 1.1809234251426803 V

## Tolerance

`rel_tol = 1e-06` on `reversible_cell_voltage` (V). The reference is an exact
algebraic closed form with CODATA constants, so a 1e-6 relative tolerance is
appropriate and is far stricter than the 15 % platform acceptance floor.

## ref vs got

| quantity | ref (V) | got (V) | rel_err | verdict |
|---|---|---|---|---|
| reversible_cell_voltage | 1.1809234251426803 | 1.1809234251426803 | 0.0 | PASS (<= 1e-6) |

Diagnostics (not verdict quantities, all from `results.json`):

| diagnostic | ref | got | abs diff |
|---|---|---|---|
| dE/dT temperature coefficient (V/K) | -0.000854 | -0.000854 | 7.36e-17 |
| delta E on doubling P_H2 (V) | 0.010546966459729799 | 0.010546966459729967 | 1.68e-16 |
| E at standard condition 25 C / 1 atm (V) | 1.229 | 1.229 | 0.0 |

## Reproduce

    python benchmarks/TP-NERNST-PEMFC/run.py --T 353.15 --P-H2 202650 --P-O2 21278
    python -m pytest tests/test_benchmark_tp_nernst_pemfc.py -q

## Figures / curves

`docs/m32783/fig_nernst_E_T.png` — reversible cell voltage vs operating
temperature (E-T curve) with the benchmark operating point marked
(produced in the independent-review round, mission m32783).

## Limitations

- Single operating point-point verification of an algebraic closed form; it
  does not exercise a full cell model (activation/ohmic/concentration
  overpotentials, membrane water transport, degradation).
- The -0.85 mV/K temperature coefficient is the Larminie & Dahn (2003)
  engineering approximation; other sources use slightly different
  coefficients, which would shift E by < 1 mV over the 25-80 C range.
- Applies to the reversible (thermodynamic) potential only; real cell voltage
  is lower by the sum of overpotentials.
