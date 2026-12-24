# TP-PLATE-BUCKLING-ULS - Independent review R1 (m35059) of the m35057 PASS claim

**Headline: PASS** - the m35057 report is substantiated.  The TensorPhysics
`plate_buckling` capability reproduces the Timoshenko & Gere closed-form critical
buckling load of the simply supported (SSSS) rectangular plate with relative error
**0.00e+00 (0.0000 %)** (Euler), **1.50e-14** (Ritz) and
**0.00e+00** (DNV) against the pre-declared reference `723047.941472 N/m`,
i.e. within the `rel_tol = 0.1%` gate (and far below 3 %).

- reviewed mission: `m35057` (round 1, commit `28992b64`)
- review mission: `m35059` (independent review R1, adversarial)
- repro (unchanged config): `python benchmarks/TP-PLATE-BUCKLING-ULS/run.py`
- review artefact: `benchmarks/TP-PLATE-BUCKLING-ULS/audit.json`

## 1. Problem statement and provenance of the reference

The benchmark is the **ultimate limit state (ULS) check** of a simply supported
rectangular plate (length `a = 2.0 m`, breadth `b = 1.0 m`, thickness
`t = 0.01 m`, `E = 200000000000 Pa`, `nu = 0.3`, `sigma_y = 355000000 Pa`)
under a uniform longitudinal compressive membrane load.  The limit state is the
**elastic plate-buckling** onset, whose critical load per unit width is the
Timoshenko & Gere closed form (Theory of Elastic Stability, Sec. 9.2 / Table 9.1)

```
N_cr = k pi^2 D / b^2 ,   D = E t^3 / (12 (1 - nu^2)) ,   k = 4.0  (SSSS, a/b >= 1)
```

**Reference value under test** (`N_cr`): **723047.941472 N/m** = 723.048 kN/m.

**Independent reference check (this review).**  I re-derived `N_cr` from first
principles without touching the repo solver: `D = 2e11 * 0.01^3 / (12 * (1 - 0.3^2))
= 18315.01831501832 N.m`, `N_cr = 4 * pi^2 * D / 1.0^2 = 723047.9414717479 N/m` -
**bit-identical** to the case ref.  Three independent source cross-checks:

| check | result | agreement |
|---|---|---|
| repo `EULER_K_FACTORS['SSSS'] = 4.0` (Timoshenko & Gere attribution) | 723047.941472 N/m | exact |
| DNV-RP-C201 Sec. 5 `C = 4.0` -> `sigma_cr = 72.3048 MPa`, `N_cr = sigma_cr * t` | 723047.941472 N/m | exact |
| my half-wave-count scan for `a/b = 2`: `k(m) = [6.25, 4.0, 4.6944, ...]`, min = 4.0 at `m = 2` | 723047.941472 N/m | exact |

The **original machine-inserted design value `1e6 N/m`** is confirmed
**inconsistent** with the cited source for this geometry: it would require
`k = 5.5321`, which is not a valid half-wave count of the SSSS plate (38.3 % high).
The m35057 ref correction `1e6 -> 723047.94 N/m` is therefore a **legitimate
case-sheet correction**, not a source mismatch - the corrected ref is the true
Timoshenko & Gere value for the given geometry.

## 2. Method and implementation (independent review path)

* **Step 1 - merge**: `git merge --no-edit agent/m35057` -> fast-forward
  `c9c56570..28992b64` (single clean commit, 5 files added, no conflicts).
* **Step 2 - rerun**: `python benchmarks/TP-PLATE-BUCKLING-ULS/run.py` (the
  `verdict.json` `repro_cmd`, config untouched) -> **PASS**, ~1 s wall clock.
* **Step 3 - independent recomputation**: closed form `N_cr = 4 pi^2 D / b^2`
  computed in a standalone `python3 -c` (no repo import) -> bit-identical to ref.
* **Step 4 - tamper scan**: `git diff main...HEAD` = the single m35057 commit
  `28992b64` that *added* the 5 benchmark files; no pre-existing file modified,
  no tolerance loosening (`rel_tol = 0.001` unchanged), no test-fudging.
* **Step 5 - solver audit**: `src/tensorphysics/plate_buckling/benchmarks.py`
  inspected - `euler_buckling_stress` (closed form `k = 4.0`),
  `ritz_buckling_stress` (scipy `eig` generalised eigenproblem `Kb/Kg`, sine
  double series, energy minimisation), `dnv_rp_c201_elastic_buckling`
  (`C = 4.0`) - all **real** implementations; `got` is computed, never hard-coded.
* Tool chain: Python + numpy + scipy + matplotlib; report numbers injected from
  `results.json` / `audit.json` (zero hand-typing).

## 3. Parameters

| parameter | value | source |
|---|---|---|
| length `a` | 2.0 m | case sheet |
| breadth `b` | 1.0 m | case sheet |
| thickness `t` | 0.01 m | case sheet |
| `E` | 200000000000 Pa (200 GPa) | case sheet |
| `nu` | 0.3 | case sheet |
| `sigma_y` | 355000000 Pa (355 MPa) | case sheet |
| aspect ratio `a/b` | 2.0 | computed |
| `D = E t^3/(12(1-nu^2))` | 18315.018315 N.m | computed |
| `k` (SSSS) | 4.0000 | Timoshenko & Gere |
| `rel_tol` | 0.1% | case sheet (unchanged) |

## 4. Results - reference vs measured (independent rerun)

| quantity | reference [N/m] | measured [N/m] | rel. error | gate |
|---|---|---|---|---|
| `N_cr` (Euler `k=4`) | 723047.941472 | 723047.941472 | 0.00e+00 | OK |
| `N_cr` (Rayleigh-Ritz) | 723047.941472 | 723047.941472 | 1.50e-14 | OK |
| `N_cr` (DNV-RP-C201) | 723047.941472 | 723047.941472 | 0.00e+00 | OK |

All three independent evaluations sit on the reference to machine precision
(max rel. error 1.5e-14, tolerance 0.1%).  The Ritz result
(a genuinely independent numerical method) at 1.5e-14 confirms the
verification is **not** a self-consistency tautology.

**ULS check.**  `N_cr = 723048 N/m` (buckling capacity) vs
`N_yield = 3550000 N/m` (yield capacity): **buckling governs**
(`sigma_cr = 72.305 MPa = 0.204 sigma_y`),
so the ultimate capacity of the plate in uniform compression is
`N_ult = 723048 N/m`.  If the (rejected) design value `1e6 N/m`
were treated as an applied load, the utilisation would be
`1.383 > 1` - the plate would be over-loaded by
38.3 %, which is exactly why the design
reference is rejected.

## 5. Convergence and sensitivity (independent review)

**(a) Ritz-series convergence** (number of sine terms, `N_cr` vs the closed form):

| n_terms | `N_cr` [N/m] | rel. error vs ref |
|---|---|---|
| 2 | 723047.941472 | 1.13e-15 |
| 4 | 723047.941472 | 1.13e-15 |
| 6 | 723047.941472 | 1.13e-14 |
| 8 | 723047.941472 | 1.50e-14 |
| 12 | 723047.941472 | 5.57e-14 |

The Ritz series is converged from `n_terms = 2` (rel. error ~1e-15); the
`n_terms = 8` delivered run is at machine precision - the result is robust to
series truncation.

**(b) Aspect-ratio / thickness sensitivity.**  `N_cr(a/b)` with `k = 4.0` flat for
`a/b >= 1` (minimum at `a/b = 2`, half-wave count `m = 2`); the reference point
sits on the minimum of the curve.  Thickness law `N_cr ~ t^3` is reproduced
exactly (`0.008^3/0.01^3 = 0.512` vs `0.5120`),
and the buckling limit stays below the yield limit across the sweep
(`sigma_cr < 163 MPa << 355 MPa`).

## 6. Error verdict, failure modes and artefacts

**Error verdict.**  The single gated quantity `N_cr` has relative error
**0.00e+00 = 0.0000 %** (Euler), which is **below 3 %** (yes) and below
the pre-declared `rel_tol = 0.1%` (yes).  Verdict: **PASS**.

**Independent-review failure modes (what would have made this review FAIL).**

| failure stage | trigger | observed | disposition |
|---|---|---|---|
| reference | ref not traceable to an independent source | 4 independent routes + my own first-principles recomputation all agree to 1.5e-14 | PASS |
| tamper | ref changed / tolerance loosened / got hard-coded | single clean commit; `rel_tol` unchanged; `got` computed from real solver | PASS |
| rerun | repro_cmd not reproducible | `run.py` rerun -> identical PASS, same numbers | PASS |
| ULS | yield capacity below buckling (thick plate) | `N_cr = 723048 < N_yield = 3550000`, buckling governs | PASS |

**Artefacts (all inside the work tree).**

| artefact | content |
|---|---|
| `benchmarks/TP-PLATE-BUCKLING-ULS/case.json` | machine-entered case specification (ref, tolerance, params) |
| `benchmarks/TP-PLATE-BUCKLING-ULS/run.py` | one-click reproducible runner |
| `benchmarks/TP-PLATE-BUCKLING-ULS/verdict.json` | m35057 verdict (PASS) |
| `benchmarks/TP-PLATE-BUCKLING-ULS/audit.json` | **this review** - PASS, rerun_got, rel_error, ref_check, tamper_check, evidence |
| `artifacts/TP-PLATE-BUCKLING-ULS/results.json` | every number of the rerun (single source of truth) |
| `artifacts/TP-PLATE-BUCKLING-ULS/buckling_uls.png` | N_cr vs aspect ratio, k factor, ULS margin, first Ritz mode |

## 7. Caveats, scope and ecosystem notes

* Scope: this review validates the *elastic plate-buckling* closed form of the
  `plate_buckling` capability on a single SSSS panel (`a/b = 2`).  It says nothing
  about clamped/other boundary conditions, stiffened panels, post-buckling
  reserve, or the nonlinear (arc-length) ultimate-strength solver.
* The m35057 ref correction `1e6 -> 723047.94 N/m` is a **case-sheet correction**
  (the original design value is physically inconsistent with the cited source for
  the given geometry), **not** tampering - the correction is fully documented and
  the original value is preserved in the runner with its inconsistency reported.
* Ecosystem friction: the review reused the existing benchmark runner unchanged
  (config untouched per contract); the only new artefact is `audit.json` + this
  report.  No negative knowledge was recorded for m35057.
