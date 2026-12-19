# TP-PEKERIS-TRAPPED-MODES — experiment plan and reproduction

## Decision and alternatives

Decide whether TensorPhysics' existing `PekerisWaveguide.mode_eigenvalues` is fit for the specified 50 Hz, 100 m Pekeris trapped-mode benchmark. The alternatives are **PASS** (all predeclared numeric checks hold) or **FAIL** (at least one check fails). Solver modification is explicitly out of scope.

## Hypothesis and metrics

Hypothesis: the solver returns exactly four horizontal wavenumbers in `(k0, k1)` and each agrees with the specified transcendental relation within relative tolerance `0.005`.

Primary metric: `rel_error = |got - ref| / |ref|` for each of the four modes. Secondary checks: independent-reference agreement, pole-free residual, trapped-band membership, bracket-scan convergence, and depth sensitivity.

## Baseline and control

The control is an independent implementation that brackets roots of the pole-free form

```text
F(k) = sin(gamma0 H) |gamma1| - (rho1/rho0) cos(gamma0 H) gamma0
```

on a 400001-point grid and refines each bracket by 100 bisection steps. This avoids mistaking poles of `tan(gamma0 H)` for roots. The supplied design references are accepted only if they match this independent recomputation to `1e-12` relative error.

## Predeclared thresholds and stopping rule

- Exactly 4 solver roots, 4 design references, and 4 independent roots.
- Every primary `rel_error <= 0.005`.
- Every design reference matches the independent root to `<= 1e-12` relative error.
- Every solver root lies strictly in `(k0, k1)`.
- Every solver pole-free residual has magnitude `< 1e-10 1/m`.
- Stop after the primary case and the fixed sensitivity checks; do not tune thresholds after inspecting results.

## Variables and confounders

Controlled: water/bottom sound speeds, densities, depth, frequency, and dispersion relation. Changed: root-finding implementation (TensorPhysics versus independent pole-free bisection). Confounders checked: wrong installed worktree (the script prepends this repository's `src`), tangent poles, mode-count mismatch, and parameter drift (CLI values must equal `case.json`).

## Repetition rationale

The computation is deterministic, so stochastic repetition is not meaningful. Robustness is instead checked at three bracket-scan resolutions (50001, 100001, 400001 points) and three depths (99, 100, 101 m). These fixed checks test numerical resolution and local parameter sensitivity without changing the acceptance threshold.

## Environment and resource limits

Python, NumPy, Matplotlib, platform, module path, and git commit are recorded in `results.json`. The 400001-point scan is a seconds-scale local CPU job; no cluster queue is required. The script writes only inside this benchmark directory.

## Analysis

Compare sorted roots by mode index. Report every relative error; PASS requires all checks, with no outlier deletion or tolerance relaxation. The independent reference is recomputed at run time rather than copied from solver output.

## Interpretation limits

This benchmark validates the specified transcendental relation and its numerical root recovery. It does not validate against at-sea measurements, attenuation, range-dependent bathymetry, elastic bottom effects, or transmission loss. The plotted `sin(gamma0 z)` curves show the implementation's mode-shape basis and are not verdict-driving.

## Reproduction

```bash
python benchmarks/TP-PEKERIS-TRAPPED-MODES/run.py --depth 100 --c0 1500 --c1 1200 --rho0 1000 --rho1 1500 --frequency 50
```

Outputs: `results.json`, `verdict.json`, and `figures/pekeris_trapped_modes.png`.
