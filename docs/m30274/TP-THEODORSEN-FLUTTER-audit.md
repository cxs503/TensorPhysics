# TP-THEODORSEN-FLUTTER - Independent Audit (R1) of m30249

**Verdict: PASS** - the m30249 PASS claim is upheld by
independent re-run and re-derivation. The coupled aeroelastic solver's static
divergence speed **U_f = 182.2651 m/s** is within **0.059 %**
of the Theodorsen (1935) analytical value **U_div = 182.3736 m/s**
(pre-declared tolerance 2%, platform gate 3 %). The independent
Theodorsen p-k eigenvalue route agrees to **0.0003 %**.

- audited mission: `m30249` (TP-THEODORSEN-FLUTTER, round 1)
- audit mission: `m30274` (independent review officer, adversarial)
- audit file: `benchmarks/TP-THEODORSEN-FLUTTER/audit.json`
- repro (one click): `python benchmarks/TP-THEODORSEN-FLUTTER/run.py --b 0.5 --a 0.0 --rho 1.225 --m 20.0 --omega_h 32.0 --omega_alpha 80.0 --x_alpha 0.1 --r_alpha2 0.25`

## 1. Problem and reference provenance

A two-degree-of-freedom (plunge `h` / pitch `alpha`) typical-section airfoil
(semi-chord `b = 0.5 m`, elastic axis at mid-chord `a = 0.0`,
static unbalance `x_alpha = 0.1`, mass `m = 20.0 kg/m`,
pitch inertia `r_alpha^2 = 0.25`, `omega_h = 32.0 rad/s`,
`omega_alpha = 80.0 rad/s`, air `rho = 1.225 kg/m^3`)
loses *static* stability at the divergence speed

    U_div = sqrt( k_alpha / (2 pi rho b^2 (a + 1/2)) ),   k_alpha = m b^2 omega_alpha^2.

**Reference.** Theodorsen, T. (1935), *General Theory of Aerodynamic
Instability and the Mechanism of Flutter*, NACA Report 496 - the quasi-steady
(`k -> 0`) limit `C(k) -> 1` of Theodorsen's lift-deficiency function. The
spec value is `182.3736138978 m/s`.

**Independent re-derivation (this audit).** With `k_alpha = 32000 N/m`,
`b = 0.5`, `a = 0.0`, `rho = 1.225`:

    coef = 2 pi rho b^2 (a + 1/2) = 2 * pi * 1.225 * 0.25 * 0.5 = 0.9621127501618743
    U_div = sqrt(32000 / 0.9621127501618743) = 182.37361389779778 m/s

matching the spec value to **1.2e-14** (machine
precision). The formula is the standard aeroelasticity result: the steady lift
`2 pi rho U^2 b alpha` acts at the quarter-chord, giving a moment arm
`(a + 1/2) b` about the elastic axis; divergence occurs when this aerodynamic
moment balances the torsional stiffness `k_alpha`. Independently confirmed
in-repo by `docs/AEROELASTIC_FSI_FLUTTER.md` (same formula, analytic value
182.374 m/s) and by the module `divergence_speed` (returns `182.37361389779778`). No
negative-knowledge entry contradicts this.

## 2. Method and implementation (what the audit re-ran)

Two *independent* routes are compared against the closed form; they share no
discretisation:

1. **Frequency domain (cross-check).** Theodorsen p-k eigenvalues with
   *per-mode* reduced-frequency tracking (`flutter_boundary_tracked`): each
   eigenvalue is iterated with its own `k_i = Im(p_i) b / U`, so the static
   divergence branch (`k -> 0`) is not masked by an oscillatory mode.
2. **Time domain (primary, the "coupled aeroelastic solver").** Partitioned
   FSI time march (`run_coupled`, scheme `tight`): Wagner/Jones rational aero
   + Newmark average-acceleration structure, fluid apparent mass folded into
   the effective mass matrix, residual sub-iterated with a finite-difference
   Newton. The critical speed is the bisection root of the windowed-RMS
   growth rate of the pitch DOF (240 steps/cycle, 14 cycles).

The audit re-ran the full benchmark (repro_cmd) plus independent study
re-runs: the p-k route, the time-domain growth at `0.97/1.03 U_div`, the
time-step convergence (spc 120/240/480), and the mass sensitivity (m 15/25).

## 3. Parameters

| parameter | symbol | value | unit |
|---|---|---|---|
| semi-chord | b | 0.5 | m |
| elastic-axis location (from mid-chord) | a | 0.0 | - |
| section mass | m | 20.0 | kg/m |
| static unbalance (CG aft of EA) | x_alpha | 0.1 | - |
| pitch inertia ratio | r_alpha^2 | 0.25 | - |
| plunge natural frequency | omega_h | 32.0 | rad/s |
| pitch natural frequency | omega_alpha | 80.0 | rad/s |
| air density | rho | 1.225 | kg/m^3 |
| torsional stiffness | k_alpha = m b^2 omega_alpha^2 | 32000 | N/m |
| mass ratio | mu = m/(pi rho b^2) | 20.788 | - |

## 4. Results: reference vs solver (audit re-run)

| quantity | ref (m/s) | got (m/s) | rel_error | tol | verdict |
|---|---|---|---|---|---|
| divergence_speed_U_div (coupled time-domain, primary) | 182.373614 | 182.265137 | 5.948e-04 | 2% | **PASS** |
| divergence_speed_U_div (Theodorsen p-k, cross-check) | 182.373614 | 182.374213 | 3.286e-06 | 2% | **PASS** |

The p-k route identifies the first instability as the **static divergence
branch** (`kind = divergence`, `k_crit = 4.18e-06 -> 0`) - exactly
the branch the closed form describes. The time-domain growth rate changes sign
across the crossing: `-1.014 /s` at `0.97 U_div` (decaying) vs `+1.218 /s` at
`1.03 U_div` (growing), the visual signature of a static (non-oscillatory)
instability.

## 5. Convergence and sensitivity (at least two points)

**Time-step convergence** (the primary quantity is invariant to the step):

| 120 | 182.265137 | 5.948e-04 |
| 240 | 182.265137 | 5.948e-04 |
| 480 | 182.265137 | 5.948e-04 |

Flat at the 1e-6 level: the bisection bracket, not the integrator, sets the
final accuracy (the march is second-order Newmark).

**Mass sensitivity** (the closed form depends on `m` only through
`k_alpha = m b^2 omega_alpha^2`; the coupled solver must track it):

| 15.0 | 157.9402 | 157.7085 | 1.467e-03 |
| 20.0 | 182.3736 | 182.2651 | 5.948e-04 |
| 25.0 | 203.8999 | 203.7764 | 6.058e-04 |

The coupled solver tracks the closed form across a 67 % mass range to
< 0.15 %.

## 6. Failure modes, tamper check, and artifacts

**Tamper check (PASS).** The audited commit `b1ba2c02` (agent/m30249) adds
only 5 new files (case.json, run.py, verdict.json, docs report, publish
script); it does **not** modify any `src/` or `tests/` file. No change to the
reference value, no loosening of the tolerance (rel_tol stays 0.02), no
test-fudging. The `got` values are produced by the solver at run time
(verified by independent re-run to the last digit), not hardcoded.

**Failure modes / friction (honest).**
- The UVLM spectral aero model does not converge the implicit coupling for
  this mid-chord (`a = 0`) case, so the sensitivity study uses the
  Wagner/Jones rational aero - a genuine ecosystem limitation, not a
  benchmark defect.
- The time-domain march trips its `diverge_factor` guard above ~1.12 U_div;
  such a march is *supercritical by construction* and is counted as `+inf`
  growth in the bisection (physically correct).
- Scope: incompressible, 2-D, linear aeroelasticity, zero damping. U_div =
  182 m/s is ~Mach 0.54, outside the incompressible model's physical
  range - the benchmark tests the *linear incompressible* theory, which is
  the stated reference.

**Artifacts.** `benchmarks/TP-THEODORSEN-FLUTTER/audit.json` (this review),
`benchmarks/TP-THEODORSEN-FLUTTER/verdict.json` (m30249),
`artifacts/TP-THEODORSEN-FLUTTER/results.json` (regenerated full numeric
surface), `artifacts/TP-THEODORSEN-FLUTTER/divergence_growth.png` (growth
rate vs U with the zero crossing at U_div).

## 7. Error determination (key quantity vs baseline)

| quantity | rel_error | <= 2% tol? | < 3 %? |
|---|---|---|---|
| divergence_speed_U_div (coupled time-domain, primary) | 5.948e-04 (0.059 %) | yes | yes |
| divergence_speed_U_div (Theodorsen p-k, cross-check) | 3.286e-06 (0.0003 %) | yes | yes |

Both routes are **< 3 %** (indeed < 0.1 %) against the Theodorsen (1935)
baseline. The m30249 PASS is **upheld**.
