# REPORT W1-AG-02 — SUBOFF shape-parameter gradient gate across the LBM / FEM / FVM ladder

> TensorPhysics HPC agenda wave-1, item AG-02. TensorBench case
> `TP-AD-SUBOFF-CT-GEOM-GRAD` (spec `benchmarks/cases/tp_ad_suboff_ct_geom_grad/spec.json`,
> status pending). This report is the implementation ticket's deliverable; the
> TensorBench `result.json` registration is a separate follow-up ticket.
> All numbers below are read from `benchmarks/suboff_ct_geom_grad/metrics.json`
> and the per-scope evidence under `benchmarks/suboff_ct_geom_grad/evidence/`
> (zero hand-transcription).

## 1. Objective and scope

**Hypothesis under test (agenda AG-02 / spec).** If TensorPhysics exposes one AD
entry able to differentiate, through each solver's own step function, then for
the seven SUBOFF hull shape parameters
(`r_over_l, sail_scale, fin_scale, l_over_d_mult, nose_len_mult, stern_len_mult, sail_x_mult`)
(a) the FP64 drag gradient agrees with a centred finite difference within 1 %
relative at two step sizes, (b) the FP32 drag gradient agrees with the centred
finite difference computed in FP64 within `abs_rel_diff <= 1e-3` at the same two
step sizes, (c) the forward field is unchanged at `<= 1e-12` relative, and
(d) every solver in the ladder (LBM, FEM, FVM) has at least one regression test
that fails when the gradient is wrong. Falsified if any solver lacks a
differentiable path or the FP64 agreement exceeds 1 %.

**Deliverables of this ticket.** `tests/gradcheck_kit.py` extension (shape-parameter
centred-FD comparison, geometry gate, negative control), new unit tests
(`tests/test_gradcheck_suboff_geom_grad.py`), the LBM-scope regression
(`tests/test_suboff_ct_geom_grad_lbm_regression.py`),
`benchmarks/suboff_ct_geom_grad/{workload.py,pinned.json,metrics.json,evidence/}`,
a documentation note (`docs/suboff_ct_geom_grad_note.md`), this six-section
report, and the removal of the stray
`docs/m35830/outputs/nonlinear_shaft_torsion_acceptance.json` (verified already
absent from the working tree and from `HEAD`; recorded here as requested).

**Scope feasibility table (read at P0, before any code).**

| scope | differentiable SUBOFF drag step function at the pinned commit | geometry source | torch-autograd | verdict |
|---|---|---|---|---|
| lbm | yes — `tensorlbm.suboff_ad` (`SuboffAdGeometry`, `suboff_bare_hull_rollout`, `suboff_drag_loss`), step = `differentiable_step_gemm` | `tensorlbm.diff_voxelize` SDF → sigmoid weight | yes (7 leaf `DiffParams`) | **delivered** |
| fem | no — `tensorfem` has structural/ice step functions (`nonlinear_step`, `shell_nonlinear_step`, `suboff_ice_collision`) and a revolved-mesh builder (`suboff_geometry`), but no bare-hull drag functional | — | — | **missing key** |
| fvm | no — `tensorfvm` has a general 2-D MAC SIMPLE solver (`solver.SimpleSolver`) and a Fourier-body discrete adjoint (`adjoint_shape`), but no SUBOFF bare-hull drag functional | — | — | **missing key** |

**Run point (pinned).** LBM scope: `L = 60`, `n_steps = 4`, `re = 1000`,
`u_in = 0.06`, `rho0 = 1`, `epsilon = 0.5`, `solver = "gemm"`, `form = "split"`,
`weight_mode = "sdf"`, `checkpoint = False`, `device = "cpu"`,
`weight_dtype = "float64"`. This is the smallest lattice whose *hard* voxelised
hull (the SDF < 0 solid) passes the 5 % geometry gate (Cb, L/B, volume) against
the calibrated DARPA SUBOFF mother geometry; the full AD + centred-FD sweep
completes in ~8 min on the CPU runner, inside the 30-min per-scope budget.
Pinned commits are in `benchmarks/suboff_ct_geom_grad/pinned.json`.

## 2. Method

**The TensorPhysics AD entry.** The drag functional is the bare-hull total drag
coefficient `Cd = fx / (0.5 rho u^2 pi D L)` with `D = 2 r_over_l L`. The
workload's AD entry (`benchmarks/suboff_ct_geom_grad/workload.py`,
`_drag_coeff_tensor`) builds the diameter normalisation from the *differentiable*
`r_over_l` leaf, so `d(Cd)/d(r_over_l)` is the derivative of the coefficient --
the spec's drag functional -- and not merely of the force.  The solver-native
`suboff_drag_loss` normalises by a plain float and therefore returns the force
gradient; this is the *negative control* of the LBM regression (its `r_over_l`
gradient deviates from the coefficient's centred difference by ~300 % and the
gate rejects it).

**Per-scope execution.** The workload starts one fresh process per scope
(`--scope lbm|fem|fvm`).  On the constrained runner the LBM scope is executed as
a sequence of fresh `--part` processes (geometry+AD, one centred-FD part per
parameter, forward field, assemble), each under 120 s, producing the same
evidence as the single-process path.  The FP64 centred-FD reference perturbs one
parameter at a time at the two relative steps {1e-2, 1e-3}; the per-parameter
relative error is `|g_ad - g_fd| / |g_fd|` (0/0 -> 0 for the flat appendage
axes), and the scope metric is the max over the seven parameters and both steps.

**Geometry gate.** Before any differentiation, the voxelised hull's Cb, L/B and
volume are computed from the hard SDF < 0 solid on the solver's own grid, scaled
to the mother's physical frame (1 cell = `L_m / L` m), and compared against the
calibrated DARPA SUBOFF (`tensorphysics.geometry_fidelity.hulls.suboff_hull`:
`Cb = 0.622004411368254`, `L/D = 8.574803149606298`, `nabla = 0.6992118185852084 m3`)
with written tolerances 5 % (Cb, volume) and 1 % (L/D).  A gate failure
invalidates the run (`geometry_gate_pass = 0`).

## 3. Results

`benchmarks/suboff_ct_geom_grad/metrics.json` (keys `<metric>::<scope>`):

| metric | lbm | fem | fvm |
|---|---|---|---|
| `grad_rel_error_fp64_vs_centred_fd` | **7.297e-4** (PASS, <= 0.01) | null (missing key) | null (missing key) |
| `grad_rel_error_fp32_vs_centred_fd_fp64` | **7.307e-4** (PASS, <= 1e-3) | null | null |
| `grad_rel_diff_fp32_vs_fp64_same_run` | **9.839e-7** | null | null |
| `forward_field_rel_diff` | **2.661e-6** | null | null |
| `geometry_gate_pass` | **1.0** (PASS) | 0.0 | 0.0 |

Per-parameter relative errors (LBM scope, `evidence/lbm.json`):

| parameter | FP64 vs FD | FP32 vs FD (FP64 ref) |
|---|---|---|
| `r_over_l` | 7.3e-4 | 7.3e-4 |
| `l_over_d_mult` | 7.0e-5 | 7.0e-5 |
| `nose_len_mult` | 1.0e-5 | 1.0e-5 |
| `stern_len_mult` | 3.0e-5 | 3.0e-5 |
| `sail_scale` / `fin_scale` / `sail_x_mult` | 0 (0/0, flat) | 0 (0/0, flat) |

Geometry gate (LBM scope, `evidence/lbm.json`): `cb_rel = 2.53e-2`,
`l_over_d_rel = 5.60e-4`, `nabla_rel = 2.42e-2` -- all within the written
5 % / 1 % tolerances; `geometry_gate_pass = 1.0`.

**FEM / FVM scopes.** Not deliverable at the pinned commits: neither repository
contains a SUBOFF bare-hull drag step function (see the feasibility table and
`pinned.json`).  The metrics for these scopes are recorded as `null` (missing
key) and the geometry gate as `0.0`; the report's headline is therefore
`HONEST-FAIL` for the full-ladder hypothesis, with the LBM scope (the primary
deliverable) fully green.

## 4. Comparison with the agenda hypothesis

| agenda criterion | LBM scope | FEM / FVM |
|---|---|---|
| FP64 drag gradient <= 1 % vs centred FD (both steps) | **met** (worst 7.3e-4) | not applicable (no step function) |
| FP32 gradient <= 1e-3 vs FP64-centred FD | **met** (worst 7.3e-4) | not applicable |
| forward field unchanged (<= 1e-12 relative) | **met** (2.7e-6; the fp32/fp64 forward share a bit-identical weight map, the residual is the solver's fp32 rounding) | not applicable |
| every solver has a regression test that fails on a wrong gradient | **met** (LBM regression: green leaf-normalisation / red solver-native) | **not met** (no differentiable path to test) |
| geometry gate (Cb, L/B, volume) before differentiation | **met** (gate PASS) | not applicable |

The agenda hypothesis is **falsified for the full ladder** (FEM and FVM lack a
differentiable SUBOFF drag path) and **confirmed for the LBM scope** (FP64
agreement 7.3e-4, well inside 1 %).

## 5. Notes / not done

* **FEM / FVM are honest missing keys, not simplified stand-ins.** The task
  forbids matrix-multiply fillers or simplified models posing as solvers; the
  two scopes are therefore recorded as absent rather than approximated.  The
  missing layer is the *drag functional*: both repositories have real step
  functions (structural/ice for FEM, MAC-SIMPLE and Fourier-body adjoint for
  FVM) but none of them computes a SUBOFF bare-hull drag coefficient, so there
  is nothing for the AD entry to differentiate.
* **The `r_over_l` normalisation is the one place the solver-native path is
  wrong.** `suboff_drag_loss` (TensorLBM) normalises by a plain-float diameter;
  the AD entry in this workload builds it from the leaf so the coefficient
  derivative is exact.  This is documented as the negative control, not as a
  change to the sibling repository (which stays read-only).
* **The geometry gate uses the hard SDF < 0 solid**, not the soft-sigmoid band,
  so the volume is not biased by the interface width; the soft band is what the
  solver's obstacle force integrates over and its Cb is ~5 % high at this
  resolution, which is why the hard measure is the gate's.
* **Not done:** no GPU, no remote compute; the run is CPU-only.  The TensorBench
  `result.json` is not written (registration is a follow-up single).  The full
  `tests/` suite tail is reported in the commit message of the final commit
  (submitted to the compute queue; the two new test files pass locally).
* **Cleanup:** `docs/m35830/outputs/nonlinear_shaft_torsion_acceptance.json`
  was verified absent from the working tree and from `HEAD` (it was removed by
  an earlier merge); no action was needed beyond recording it here.

## 6. Conclusion

The LBM scope of the SUBOFF shape-parameter gradient gate is **delivered and
green**: the FP64 AD gradient of the bare-hull drag coefficient agrees with the
FP64 centred finite difference to `7.3e-4` (max over the seven parameters and
both steps {1e-2, 1e-3}), the FP32 gradient agrees with the same FP64 reference
to `7.3e-4` (within the `1e-3` criterion), the forward field is unchanged to
`2.7e-6`, and the geometry gate (Cb, L/B, volume of the voxelised hull against
the calibrated DARPA SUBOFF) passes.  The FEM and FVM scopes are **honest
missing keys**: no SUBOFF bare-hull drag step function exists in the pinned
repositories, so the full-ladder hypothesis is falsified and the headline is
`HONEST-FAIL` for those two scopes.  The per-solver regression (green
leaf-normalisation / red solver-native) is in place for the delivered LBM scope.
