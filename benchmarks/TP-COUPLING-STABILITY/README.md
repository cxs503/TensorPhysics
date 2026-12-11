# TP-COUPLING-STABILITY

Benchmark: partitioned ice-structure coupling stability — measured fixed-point
spectral radius vs exact closed form.

- **Case spec**: `case.json` (machine-readable, from the benchmark design line)
- **One-key repro**: `python benchmarks/TP-COUPLING-STABILITY/run.py --mu 0.5 --omega 1 --dt 0.001 --t_end 0.1`
- **Zero-hand-copy numbers**: `results.json` (all report figures injected from here)
- **Verdict**: `verdict.json` (PASS/FAIL, round 1, mission m31447)
- **Figures**: `figures/` (rho_vs_mu, stability_domain, convergence_history)

## Physics

A partitioned ice-structure coupling with relaxation factor `omega` and added
mass ratio `mu = m_a/m_s` is a fixed-point iteration whose spectral radius is

    rho = |1 - omega (1 + mu)|          (exact closed form)

Stability (convergence) iff `rho < 1`, i.e. `mu < mu_c = (2 - omega)/omega`.

Reference values (cross-checked 4 independent ways: direct arithmetic, sympy,
repo closed forms in `src/tensorphysics/ice_structure/stability.py`, and
eigenvalue of the idealized 1-D fixed-point map — all agree, no correction):

| quantity | ref |
|---|---|
| rho at (mu=0.5, omega=1) | 0.5 |
| mu_c at omega=1 | 1.0 |

Tolerance: `rel_tol = 0.01` on measured vs analytical (all quantities).

## Measurement methodology (pre-declared)

* **rho (primary)**: `CouplingResult.spectral_radius` from
  `tensorphysics.ice_structure` — median of consecutive residual ratios within
  each coupling step, max over steps (existing capability, no re-implementation
  for the verdict path).
* **mu_c (primary)**: bisection on the *measured* rho crossing 1. This is the
  direct measurement of the stated physics ("converges iff rho < 1").
* **Diagnostic (NOT a verdict quantity)**: the existing
  `StabilityAnalyzer.find_critical_mu` bisects on "converged within
  max_iter=100", which is *stricter* than rho<1 (a stable iteration with
  rho=0.95 needs ~100+ sub-iterations to reach tol=1e-8 relative). It returns
  0.9033 vs 1.0 (9.67% off) — a finite-iteration artifact of that function,
  documented here so it is not mistaken for a physics failure.
* **Estimator validity flag**: the residual-ratio estimator needs >=3
  non-trivial residuals. When the iteration converges in <3 sub-iterations
  (e.g. omega=0.5, mu=0.5: 2 iterations) it returns a degenerate value; such
  `omega_scan` points are flagged `estimator_valid=false` and excluded from
  the verdict.

## Round-1 result (2026-12-11)

| quantity | ref | got | rel_error | tol | |
|---|---|---|---|---|---|
| spectral_radius_rho | 0.5 | 0.500025 | 0.0050% | 1% | PASS |
| critical_mass_ratio_mu_c | 1.0 | 0.999975 | 0.0025% | 1% | PASS |

**VERDICT: PASS**

Known limitations (honest):
1. `find_critical_mu` (convergence-based) underestimates mu_c by ~9.7% at
   omega=1 due to the finite max_iter=100 cap — a solver-API limitation, not
   a physics error. Suggested follow-up (not this mission): expose a
   rho-based boundary search or raise max_iter.
2. The residual-ratio estimator is degenerate when the iteration converges in
   <3 sub-iterations (fast-converging regimes, e.g. omega=0.5).
