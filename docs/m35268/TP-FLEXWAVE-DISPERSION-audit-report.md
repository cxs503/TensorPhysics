# PASS Independent review R2: TP-FLEXWAVE-DISPERSION (m35256) reproduced — genuine Chebyshev spectral BVP vs Squire (2007) closed form, rel err 2.68e-14 (m35268)

## 1. Case introduction (physics / geometry / parameters)

A thin elastic ice plate (Kirchhoff-Love, flexural rigidity D) floats on an
inviscid, irrotational water layer of depth h. Linearised potential flow with a
rigid bottom and the plate condition D d4(eta)/dx4 = p_w(0) yields the
flexural-gravity dispersion relation (Squire, "Remote sensing of sea ice", 2007):

    omega^2 = (g k + D k^5 / rho_w) * tanh(k h)

This round is an **independent review (R2)** of the m35256 R1 PASS claim: the
reviewer does not trust the previous report and re-derives everything.

| Parameter | Value |
|---|---|
| Wavenumber k | 0.1 rad/m |
| Water depth h | 10.0 m |
| Ice thickness t | 1.0 m |
| Young modulus E | 5.000e+09 Pa |
| Poisson ratio nu | 0.3 |
| Flexural rigidity D = E t^3/(12(1-nu^2)) | 457875457.875458 N m |
| Water density rho_w | 1025.0 kg/m^3 |
| Gravity g | 9.81 m/s^2 |
| Chebyshev modes (gate) | 32 |
| Spec ref (task) | 2.0369644 rad/s |
| Verified ref (exact D) | 2.036964430261 rad/s |
| rel_tol | 1e-06 |

## 2. Method and implementation (independent review path)

1. **Merge**: `git merge --no-edit agent/m35256` (fast-forward 707340f4..961a9c81).
2. **Rerun**: `python benchmarks/TP-FLEXWAVE-DISPERSION/run.py --k 0.1 --h 10 --t 1 --E 5e9 --nu 0.3 --N 32` (local ~2 s, <10 min).
3. **Independent reference recomputation** (no benchmark code): closed form with
   exact D = E t^3/(12(1-nu^2)) = 457875457.875458 N m -> 2.036964430261 rad/s.
4. **Solver genuineness**: interior ODE residual of the collocated mode shape,
   rigid-bottom residual, surface-slope match, N-sweep, and an
   **anti-tautology perturbation** (interior ODE coefficient alpha=1 -> 2 must
   change the eigenvalue; a tautological surface-row implementation would not).
5. **Tamper check**: `git show 961a9c81` (m35256 commit) - pure ADD of 10 files,
   solver `src/tensorphysics/ice_wave/flexural.py` and existing benchmarks untouched.
6. **Regression**: `pytest tests/test_benchmark_tp_flexwave_dispersion.py` (3/3).

Numerical path (closed form never used inside it):
1. `spectral_mode_shape` collocates (D^2 - k^2) phihat = 0 on Chebyshev-Lobatto
   nodes with rigid bottom phihat'(-h) = 0 and surface normalisation phihat(0) = 1.
2. Surface slope from the ODE identity phihat'(0) = k^2 int(phihat dz) with
   Clenshaw-Curtis quadrature.
3. Eigenvalue from the surface plate/Bernoulli condition
   omega^2 = (D k^4 + rho_w g) phihat'(0) / rho_w.

## 3. Computed results (independent rerun)

| N (modes) | omega (rad/s) | rel error vs ref |
|---|---|---|
| 8 | 2.036964430154 | 5.262e-11 |
| 16 | 2.036964430261 | 5.886e-15 |
| 32 | 2.036964430261 | 2.682e-14 |

Mode-shape diagnostics (N = 32): phat(0) = 1.000000000
(normalisation), phat(-h) = 0.648054274, surface slope
0.076159415596 1/m vs closed form 0.076159415596 1/m
(rel 5.38e-14), rigid-bottom residual |phat'(-h)| =
4.03e-14 1/m.

Anti-tautology perturbation: interior ODE coefficient alpha=1 -> 2 changes the
eigenvalue from 2.036964430261 to 2.61625389941886 rad/s (28% shift) - the
interior discretization GENUINELY constrains the eigenvalue (the m29982 MOCK
was bit-identical under the same perturbation).

## 4. Result figures

See embedded figures: dispersion curve vs closed form, depth mode shape vs
analytic cosh profile, and the N-convergence plot.

## 5. Notes and limitations

- The spec locator's "D = 4.5788e8 N m -> 2.0369644 rad/s" is internally
  rounded: omega(4.5788e8 N m) = 2.036972714344 rad/s,
  whereas the stated 2.0369644 rad/s corresponds to the exact D (rel diff
  1.49e-08 << rel_tol 1e-06). The m35256
  benchmark honestly documents this and gates on the verified exact-D value.
- The N = 32 error 2.68e-14 sits at the double-precision floor (roundoff-
  dominated, not discretisation-dominated); N=64 gives 2.07e-13.
- Scope: linear waves, homogeneous inviscid water, Kirchhoff-Love plate without
  plate inertia; domain truncation (max_kh = 18) not triggered (k h = 1.0).
- Independent-review limitation: no external literature fetch beyond the repo's
  own documentation; the Squire (2007) closed form is a textbook result,
  independently re-derived numerically in this audit.

## 6. Error judgement (vs Squire 2007 closed form, exact D)

| Quantity | ref | got | rel error | < 3%? |
|---|---|---|---|---|
| omega (rad/s) | 2.036964430261 | 2.036964430261 | 2.682e-14 | yes (also < rel_tol 1e-06) |
| surface slope (1/m) | 0.076159415596 | 0.076159415596 | 5.375e-14 | yes |
| rigid bottom phat'(-h) (1/m) | 0 | 4.025e-14 | n/a (residual) | satisfied |

Verdict: **PASS** (independent review of m35256; rel error 2.68e-14 <=
rel_tol 1e-06). Audit: `benchmarks/TP-FLEXWAVE-DISPERSION/audit.json`
(mission_id m35268). Regression guard:
`tests/test_benchmark_tp_flexwave_dispersion.py` (3 tests, all green).
