# Independent reference correction — TP-STOKES-SPHERE (2026-12-15)

Related P0 triage: #420, #421. Fixed base: `6d02c99e3d738c138fd9dfd6debffcabef55ef9b`.

## Scientific defect

The legacy benchmark multiplies the unbounded drag by a polynomial smaller than one. It labels this result the exact concentric no-slip cavity drag. This reverses the wall effect and also uses the wrong coefficients for these boundary conditions. Keh and Chou, *Chemical Engineering Science* 59 (2004), 407–415, [doi:10.1016/j.ces.2003.10.006](https://doi.org/10.1016/j.ces.2003.10.006), p. 410, Eqs. (17)–(18), define the mobility as F_unbounded/F_cavity. The correct drag ratio is its reciprocal. Factoring the denominator yields the numerically stable expression in stokes_reference.py.

Local test of the exact new reference/test blobs (Git hashes f20c27c2b89b1eb87a4dcfd5d82d7d6eb2777430 and 864d00f0d651cb0fa567158f2c501702bd95a8cb):
```
python -m pytest -q tests/test_stokes_sphere_reference.py
.............                                                            [100%]
13 passed in 0.06s
```

An independent four-equation streamfunction boundary solve (not the production factor expression) gives the following drag ratios:

| a/L | New reference | Independent solve |
|---:|---:|---:|
| .005 | 1.0113776828808538 | 1.0113776828808543 |
| .1 | 1.2861963385482684 | 1.2861963385482682 |
| .2 | 1.7558453237410068 | 1.7558453237410065 |
| .5 | 7.294117647058823 | 7.294117647058826 |
| .7 | 37.82961598799534 | 37.82961598799534 |
| .9 | 1209.778434268834 | 1209.778434268743 |

Maximum relative difference across these six comparisons: 7.53e-14. Also tested the unbounded limit, increasing drag with confinement, near-contact divergence and six invalid radius cases.

## Historical result reinterpretation (NOT a fresh FEM run)

Source: [fixed archived results.json](https://github.com/cxs503/TensorPhysics/blob/6d02c99e3d738c138fd9dfd6debffcabef55ef9b/benchmarks/TP-STOKES-SPHERE/results.json). The original FEM drag, case and 2% unbounded acceptance gate are unchanged. Recomputing only the analytical denominator at a=.01 m, L=2 m:

| Quantity | Value |
|---|---:|
| Archived FEM drag (N) | 0.001910089015766035 |
| Unbounded reference (N) | 0.001884955592153876 |
| Legacy incorrect cavity reference (N) | 0.0018651263517634699 |
| Correct cavity reference (N) | 0.0019064020191258948 |
| Legacy cavity relative error | 2.41070337996421% |
| Corrected cavity relative error | 0.19340079391180344% |
| Unbounded relative error (unchanged) | 1.3333695348992163% |

This is a correction to a reference, not a numerical performance improvement. Historic results, verdict and m31861 audit are retained unmodified; their cavity values, wall-effect statements and cavity-error convergence interpretations are superseded pending fresh runs. The existing unbounded gate has NOT been weakened. Finite-Re and residual compressibility limitations still apply.

## CI defect

[Base CI](https://github.com/cxs503/TensorPhysics/actions/runs/49425751188/job/152137544132) reports three ImportErrors because TP-STOKES-SPHERE imports the already cached TP-MASS-CONSERVE-COUPLE run.py. Isolate run/fast_assembly/fast_shape using a unique package name and relative sibling imports, keeping direct CLI mode. Add collision regression and keep all original numerical assertions except correcting the physically wrong analytical formula assertion.

Full FEM, CLI, collision regression and matrix CI were NOT run locally: GitHub DNS resolution is unavailable for full checkout. Require fresh full CI, independent review, raw FEM/convergence artifacts, and review of all other red gates before merging. Do not treat the analytical tests as engineering or scientific acceptance of the solver.
