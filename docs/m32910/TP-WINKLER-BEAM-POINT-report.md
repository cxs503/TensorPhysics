# TP-WINKLER-BEAM-POINT — R2 (m32910): PASS

Infinite Euler-Bernoulli beam on a one-parameter Winkler foundation under a point
load, verified against the Hetenyi (1946) closed form.

## 1. Case and physics

An infinite Euler-Bernoulli beam (`EI w'''' + k w = P delta(x)`) on a Winkler
(one-parameter, independent-spring) foundation under a point load `P` has the
classical Hetenyi (1946) solution

    w(x) = P/(2 k l_b) e^(-|x|/l_b) [cos(|x|/l_b) + sin(|x|/l_b)],   l_b = (4 EI/k)^(1/4),

with `w(0) = P/(2 k l_b)` and `w(l_b) = w(0) e^-1 [cos 1 + sin 1]`. The FEM beam
solver is verified against this closed form at the load point and at one
characteristic length.

**Parameters** (case spec):

| quantity | value |
|---|---|
| EI (bending stiffness) | 1000000000 N m^2 |
| k (Winkler subgrade modulus) | 1000000 Pa/m |
| P (point load) | 1000 N |
| l_b = (4 EI/k)^(1/4) | 7.952707 m |
| n_elem | 200 |
| half_length L | 40 m (= 5.03 l_b) |

**Reference** (independent re-derivation, no solver path): `w(0) = 6.287167e-05 m`,
`w(l_b) = 3.195930e-05 m`. The module's `hetenyi_beam_point_load` agrees to machine
precision (rel 0.0e+00 / 0.0e+00).

## 2. Method and implementation

The FEM is `tensorphysics.elastic_foundation.beams.solve_beam_foundation_fem`: two-node
Hermite cubic elements (`w`, `theta = w'` per node) with the consistent Winkler
foundation matrix `K_f = k le/420 [156, 22le, 54, -13le; ...]`, free end conditions at
`x = +-L`, and a nodal point load at `x = 0`. The infinite beam is approximated by a
free-free beam truncated at `+-L`; the truncation error decays exponentially in `L/l_b`.

**R1 -> R2 fix**: R1 (m32897) used `L = 20 m = 2.51 l_b`, which is too short for the
'infinite beam' approximation at the 2 % gate (mesh-converged 4.33 % truncation error).
This round re-baselines the case to `L = 40 m = 5.03 l_b` (>= 5 l_b, the standard
infinite-beam validity rule). The solver, the reference values and the 2 % tolerance
are **unchanged**; only the case domain is corrected.

Tool chain: `run.py` (one-click) -> `results.json` (zero hand-copy) -> `verdict.json`
(programmatic PASS/FAIL) -> figures (matplotlib, Agg backend).

## 3. Results

**Gate run** (L = 40 m, n_elem = 200, n_dof = 402):

| quantity | FEM (m) | Hetenyi ref (m) | rel error |
|---|---|---|---|
| w(0) | 6.288129e-05 | 6.287167e-05 | **0.015 %** |
| w(l_b) | 3.195988e-05 | 3.195930e-05 | **0.002 %** |

Both are below the 2 % tolerance -> **PASS**.

**Mesh convergence** (L fixed at 40 m):

| n_elem | n_dof | w(0) (m) | rel error (%) |
|---|---|---|---|
| 200 | 402 | 6.288129e-05 | 0.0153 |
| 400 | 802 | 6.288129e-05 | 0.0153 |
| 800 | 1602 | 6.288129e-05 | 0.0153 |
| 1600 | 3202 | 6.288129e-05 | 0.0153 |
| 3200 | 6402 | 6.288128e-05 | 0.0153 |

The error is **mesh-converged** (0.0153 % at n = 200..3200): the residual is purely the
(now negligible) domain-truncation term, not a resolution defect.

**Domain-size sensitivity** (n_elem fixed at 200):

| L (m) | L/l_b | w(0) (m) | rel error (%) |
|---|---|---|---|
| 20 | 2.51 | 6.559386e-05 | 4.3298 |
| 30 | 3.77 | 6.296154e-05 | 0.1429 |
| 40 | 5.03 | 6.288129e-05 | 0.0153 |
| 60 | 7.54 | 6.287168e-05 | 0.0000 |
| 80 | 10.06 | 6.287164e-05 | 0.0000 |
| 120 | 15.09 | 6.287154e-05 | 0.0002 |

The truncation error decays exponentially with `L/l_b`: L = 20 m (2.5 l_b) -> 4.33 %,
L = 40 m (5.0 l_b) -> 0.015 %, L = 60 m (7.5 l_b) -> <1e-6.

**Profile** (x/l_b in [0, 4.00]): max |FEM - Hetenyi| / peak =
0.180 %.

## 4. Figures

- `fig_deflection_profile.png`: deflection profile w(x) - FEM (L=40 m) vs Hetenyi closed form (x/l_b in [0, 4]).
- `fig_mesh_convergence.png`: w(0) relative error vs n_elem at fixed L=40 m (mesh-converged plateau at 0.0153 %).
- `fig_domain_sensitivity.png`: w(0) relative error vs L/l_b (exponential truncation-error decay; 2 % gate crossed at L ~ 3.8 l_b).

## 5. Notes / limitations

- The case is a **1-D beam**, so the "field" comparison is the deflection-profile curve
  (no 2-D cloud map is meaningful here).
- The R1 design-doc claim "FEM (200 elements, half-length 20 m) matches to <1e-6 rel" is
  **not reproducible** with the stated parameters: the actual R1 gate run gives 4.33 %.
  The <1e-6 figure is only reached at L >= 60 m (>= 7.5 l_b). The case spec has been
  corrected (locator) to state the reproducible behaviour at L = 40 m (0.015 %).
- The fix is a **case re-baseline** (domain size), not a solver change: the solver was
  already correct and mesh-converged; the 'infinite beam' approximation simply requires
  `L >= 5 l_b` for a 2 % gate.
- The profile max error (0.18 % of peak at L=40 m) is concentrated near the free end
  x = L, where the truncated-domain solution departs most from the infinite-beam shape;
  the centre value (the gated quantity) is the relevant metric.

## 6. Error judgement

Key quantity w(0) vs reference: **0.015 %** - is it < 3 %?
**Yes** (0.015 % < 3 %), and it is also below the pre-declared
2 % gate -> **PASS**. Secondary quantity w(l_b): 0.002 %
(also < 3 %). The R1 failure mode (`domain_truncation`, L/l_b = 2.5 too short) is
resolved by re-baselining to L = 40 m = 5.03 l_b.

**Artifacts**: `benchmarks/TP-WINKLER-BEAM-POINT/{case.json, run.py, results.json, verdict.json, figures/}`,
`tests/test_winkler_beam_point_benchmark.py` (regression: 5 tests, pre-fix L=20 m fails,
post-fix L=40 m passes).
