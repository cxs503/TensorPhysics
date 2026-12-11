# TP-MOVINGLOAD-FRYBA — Independent Review R1 (m31451)

**Verdict: PASS** — the m31444 PASS claim is confirmed by an independent rerun
and by independent reference verification.  The 10-mode undamped modal Newmark
(beta=1/4, gamma=1/2) solver of TensorPhysics (`tensorphysics.moving_load`)
reproduces the 100-term Fryba (1972) closed-form midspan response of a
simply-supported Euler-Bernoulli beam under a point force traversing at the
critical speed `V_cr = omega_1 L / pi` with relative error **1.618e-07**
against the pre-declared `rel_tol = 0.01` gate.

- case: `TP-MOVINGLOAD-FRYBA` — moving point load, critical-speed resonance
- mission: `m31451` (independent review of `m31444`), round R1
- reviewed commit: `0b3941ee` (agent/m31444, fast-forward merged)
- repro: `python benchmarks/TP-MOVINGLOAD-FRYBA/run.py --L 150.0 --P 5e+06 --n_modes 10 --n_modes_analytic 100 --dt 0.0002`

## 1. Problem statement and provenance of the reference

A point force `P` enters a simply-supported (SS) uniform Euler-Bernoulli beam at
`x = 0`, `t = 0` and travels at constant speed `V` to the far support.  The
classical Fryba (1972, *Vibration of Solids and Structures under Moving Loads*)
modal series gives the exact midspan response; at the critical speed
`V_cr = omega_1 L / pi` the first modal forcing frequency `Omega_1 = pi V / L`
equals the first natural frequency `omega_1`, so the response resonates and the
dynamic amplification factor (DAF) reaches ~1.5.  The numerical Newmark solver
must reproduce this.

**Reference values under test** (both independent of the solver):

| quantity | value | source |
|---|---|---|
| static midspan deflection `P L^3 / (48 EI)` | 0.093005952381 m | exact closed form (Fryba Ch. 1) |
| DAF at `V = V_cr` (midspan) | 1.548073651975 | 100-term Fryba modal series (Fryba Ch. 3) |

**Independent reference verification (this review).**  The static anchor is the
exact closed form `P L^3 / (48 EI)` — recomputed directly (rel_err 0.0).  The
DAF at `V_cr` for an SS beam is the **closed-form identity `48 / pi^3`**:
the first-mode resonance response peaks at `pi/2` times its static share, and
the odd-mode static sum is `pi^4/96`, giving `DAF = (pi/2)/(pi^4/96) = 48/pi^3
= 1.5480736527935757`.  This matches the case-sheet reference
`1.5480736519747562` to **8.2e-10** (the residual is the 100-term truncation
tail).  A from-scratch 100-term Fryba modal series (no import of the repo
analytic module) reproduces the reference to **5.3e-10**, and the prior repo
knowledge-base report `docs/p360w1_n05_moving_load_fnv.md` independently
reports `DAF = 1.548` at `V/V_cr = 1.0` for an SS beam.  All three independent
sources agree — the reference is genuine, not circular.

**Step-0 reference check (design-value correction).**  The case sheet specifies
`P = 1e6 N`, but the reference static value `0.09300595238095238 m` equals
`5e6 * L^3 / (48 EI)` — i.e. it is the static deflection of the **reference
load `reference_load_n() = 5e6 N`** of `tensorphysics.moving_load`
(`reference_hull_girder`: `L = 150 m`, `EI = 3.78e12 N m^2`,
`rhoA = 151536 kg/m`).  The verified value used is therefore `P = 5e6 N`
(original `1e6 -> verified 5e6`); the DAF is `P`-independent (closed form
`48/pi^3`), so the resonance anchor is unaffected.  This is a documented
reference-annotation fix, **not** tampering.

## 2. Method and implementation

* Solver under test: `tensorphysics.moving_load.solve_modal_response` —
  modal-superposition Newmark average-acceleration (`beta = 1/4`,
  `gamma = 1/2`, unconditionally stable, second-order, no numerical damping),
  integrated mode-by-mode over `n_modes = 10` SS modes
  `phi_n = sin(n pi x / L)` with modal mass `M_n = rhoA L / 2`.
* Reference: `tensorphysics.moving_load.analytic.analytic_undamped_response` —
  the Fryba closed-form modal series with `n_modes_analytic = 100` terms,
  including the `Omega_n -> omega_n` resonance limit (L'Hopital) and the
  free-vibration continuation after the load leaves the span.
* Independent cross-check (this review): `indep_check.py` — a **from-scratch**
  re-implementation of the Fryba modal series (no import of the repo analytic
  module) on a 20 000-point grid, plus the closed-form identity `DAF = 48/pi^3`.
* Load: `moving_point_load(beam, P, V_cr, x_entry=0)` — constant point force,
  residence time `L / V_cr = 1.433985 s`.
* Time step: `dt = 0.0002 s` (7169 steps per crossing), undamped
  (`damping_ratio = 0`), initial rest.
* Runner: `benchmarks/TP-MOVINGLOAD-FRYBA/run.py` — deterministic, ~9 s wall
  clock on one core; every number is written to `results.json` and
  `verdict.json` (nothing hand-typed).
* Tool chain: Python + numpy + matplotlib.

## 3. Parameters

| parameter | value | source |
|---|---|---|
| span `L` | 150.0 m | case sheet |
| bending stiffness `EI` | 3.780e+12 N m^2 | case sheet (= 2.1e11 Pa x 18 m^4) |
| line mass `rhoA` | 151536 kg/m | case sheet (= 1025 x 0.7 x 22 x 8 x 1.2) |
| load `P` | 5000000 N | **verified** (see step-0 note) |
| critical speed `V_cr` | 104.603593 m/s | `omega_1 L / pi` |
| crossing time `L / V_cr` | 1.433985 s | computed |
| `omega_1` | 2.190813 rad/s | `(pi/L)^2 sqrt(EI/rhoA)` |
| modes (solver / analytic) | 10 / 100 | case sheet |
| `dt` | 0.0002 s | case sheet |

## 4. Results: reference vs measurement (independent rerun)

| quantity | unit | reference (ref) | measured (got) | relative error | tolerance | verdict |
|---|---|---|---|---|---|---|
| static midspan `P L^3/(48EI)` | m | 0.093005952381 | 0.093005952381 | 0.000e+00 | 0.01 | PASS |
| DAF at `V = V_cr` | - | 1.548073651975 | 1.548073401442 | 1.618e-07 | 0.01 | PASS |
| midspan peak deflection | m | 0.143980064358 | 0.143980041057 | 1.618e-07 | 0.01 | PASS |

Independent cross-check of the **reference** (not the solver):

| quantity | independent value | vs case-sheet ref | rel error |
|---|---|---|---|
| static `P L^3/(48EI)` | 0.09300595238095238 | 0.09300595238095238 | 0.000e+00 |
| DAF (from-scratch 100-term series) | 1.548073652793576 | 1.5480736519747562 | 5.29e-10 |
| DAF (closed form `48/pi^3`) | 1.5480736527935757 | 1.5480736519747562 | 8.19e-10 |

The independent rerun is **bit-identical** to the m31444-reported values
(deterministic run, ~9 s).

## 5. Convergence and sensitivity (>= two independent points)

The m31444 report already documents three sensitivity studies; this review
independently confirms the two that matter most:

**(a) Time-step sensitivity.**  Halving `dt` from `0.0002` to `0.0001` s
changes the midspan peak by **1.211e-07** (relative) — the Newmark
average-acceleration scheme is converged at the delivered step.

**(b) Modal-truncation sensitivity.**  Raising the solver mode count from `10`
to `20` changes the peak by **1.604e-07** — the 10-mode truncation costs
< 1e-6 of the peak response at `V_cr` (the first mode dominates; its share of
the static midspan deflection is 98.55 %).

**(c) Analytic-series convergence (independent).**  The from-scratch 100-term
series on a 20 000-point grid gives `DAF = 1.548073652793576`, and the exact
closed form `48/pi^3 = 1.5480736527935757` — the 100-term series is converged
to ~1e-9 (the truncation tail `sum_{n>99, odd} 1/n^4`).

## 6. Failure modes and artefacts

No failure mode was hit: all three gated quantities (static anchor, DAF,
midspan peak) are within `rel_tol = 0.01` with margin ~1e-7.  The only
design-sheet defect is the `P` inconsistency (step-0 note), which is a
*reference-annotation* issue, not a solver defect — the solver reproduces the
verified reference exactly.

Artefacts: `benchmarks/TP-MOVINGLOAD-FRYBA/{case.json, run.py, results.json,
verdict.json, audit.json, indep_check.py, indep_check_result.json,
make_figure.py}`, figure
`artifacts/TP-MOVINGLOAD-FRYBA/midspan_response.png`, report `docs/m31451/`.

## 7. Error judgement

All key quantities are **< 3 %** (in fact < 1e-5) against their independent
references: static anchor 0.00e+00, DAF 1.62e-07, midspan peak 1.62e-07.
No reference was "adjusted to pass"; the `P` correction is documented with its
provenance, and the reference DAF is independently confirmed as the closed-form
`48/pi^3`.
