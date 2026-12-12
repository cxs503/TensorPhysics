# TP-TIMOSHENKO-FREQ - Independent audit (round 2, mission m31613)

**Headline: PASS** - the round-1 PASS of m31595 is **independently confirmed**.
The shear-flexible Timoshenko beam FEM reproduces the closed-form
shear-deformation frequencies of Timoshenko (1921) with relative error
**0.049 % / 0.197 % / 0.440 %**
for n = 1 / 2 / 3 at `n_elem = 80`, all within the pre-declared
`rel_tol = 0.01` gate.

- audited commit: `80d9c33e` (m31595, round 1) - fast-forward merged into this worktree
- repro: `python benchmarks/TP-TIMOSHENKO-FREQ/run.py --n_elem 80 --n_modes 3`
- audit artifact: `benchmarks/TP-TIMOSHENKO-FREQ/audit.json`

## 1. Problem statement and provenance of the reference

A **simply-supported** uniform Timoshenko beam (shear-deformable, rotary inertia
neglected) has natural frequencies *lower* than the Euler-Bernoulli values
because transverse shear adds compliance.  The classical closed form
(Timoshenko 1921, *On the correction for shear of the differential equation for
transverse vibrations of prismatic bars*):

```
omega_n = (n*pi/L)^2 * sqrt(EI/rhoA) / sqrt(1 + (n*pi/L)^2 * EI/(kappa*G*A))
```

**Reference values under test** (rad/s): omega_1 = 509.690955,
omega_2 = 2029.440082, omega_3 = 4531.906794.

**Independent source check (this audit)**: the formula was re-derived from the
Timoshenko beam equations (SS ansatz `w = W sin(n pi x/L)`, `psi = Psi cos(...)`,
eliminating `psi`) and recomputed from the case parameters
`EI = 2100 N.m^2`, `rhoA = 0.785 kg/m`, `kappa*G*A = 6.730769e6 N`:
509.690955 / 2029.440082 / 4531.906794.
The design-sheet values (509.691 / 2029.44 / 4531.91) match to < 1e-4 relative
(sheet rounded to 3-5 significant figures).  The formula is also corroborated by
the repo's own docs (`docs/HULL_HYDROELASTIC_SPRINGING_WHIPPING.md`, shear
softening gate) and existing tests (`tests/test_hull_hydroelastic.py`).
**Source matches - no correction needed.**

## 2. Method and implementation (independent reconstruction)

* Solver under test: the standard two-node **shear-flexible Timoshenko beam
  element** (DOFs `w`, `theta` per node; shear parameter
  `phi = 12 EI/(kappa G A L_e^2)` in the stiffness, consistent mass with
  translational + rotary inertia) - `tensorphysics.hull_hydroelastic.timoshenko`.
* Boundary conditions: **simply supported** - `w(0) = w(L) = 0` (DOFs 0 and
  `n_dof-2` removed); section rotation free.
* **Independent reconstruction (this audit)**: the same element was re-assembled
  from scratch and the generalised eigenproblem `K phi = omega^2 M phi` was
  solved with `scipy.linalg.eigh` (a different solver path than the
  Cholesky-whitening used by the runner) at `n_elem = 80` and `n_elem = 400`.
  The independent eigenvalues match the committed `got` to ~1e-8 (machine
  precision) - **the got values are genuine eigenvalues, not hardcoded**.
* Discretisation: `n_elem = 80` uniform elements, `n_modes = 3`.
* Tool chain: Python 3.11.6, numpy, scipy, matplotlib.

## 3. Parameters

| parameter | value | source |
|---|---|---|
| area `A` | 0.0001 m^2 | case sheet |
| Young `E` | 2.100e11 Pa | case sheet |
| shear `G = E/(2(1+nu))` | 8.077e10 Pa | case sheet |
| inertia `I` | 1.0e-8 m^4 | case sheet |
| length `L` | 1.0 m | case sheet |
| `nu` | 0.3 | case sheet |
| density `rho` | 7850.0 kg/m^3 | case sheet |
| shear factor `kappa` | 0.833333 (5/6) | case sheet |
| `EI` | 2100.0 N.m^2 | computed |
| `rhoA` | 0.785 kg/m | computed |
| `kappa*G*A` | 6730769.23 N | computed |
| `n_elem` | 80 | case sheet |
| `n_modes` | 3 | case sheet |

## 4. Comparison table (ref vs got + error)

| mode | ref [rad/s] | FEM [rad/s] | rel_error | gate |
|---|---|---|---|---|
| 1 | 509.690955 | 509.439679 | 0.0493 % | PASS |
| 2 | 2029.440082 | 2025.449680 | 0.1966 % | PASS |
| 3 | 4531.906794 | 4511.952029 | 0.4403 % | PASS |

All three modes **PASS** the `rel_tol = 1 %` gate.  The residual is the rotary
inertia (included in the FEM consistent mass, neglected by the closed-form
reference) - a *physical* difference, not a discretisation or tampering
artefact.  The full Timoshenko closed form (shear + rotary,
`+ (n pi/L)^2 I/A` in the denominator) gives
509.440390 / 2025.494407 / 4512.447958 rad/s, which the FEM approaches to
< 0.01 % - confirming the physical interpretation.

## 5. Convergence / sensitivity (independent checks)

* **Mesh convergence**: `n_elem = 20 -> 160` moves omega_1 by 0.0012 rad/s
  (2.28e-06 relative), omega_2 by 0.0731 rad/s
  (3.61e-05), omega_3 by 0.8091 rad/s
  (1.79e-04); an independent `n_elem = 400` run gives
  509.439618 / 2025.445983 / 4511.911038 - the element is essentially converged
  at 20 elements; the residual vs the closed form is dominated by the
  rotary-inertia term, not by mesh size.
* **Solver-path independence**: Cholesky-whitening (`numpy.linalg.eigvalsh`)
  vs generalised `scipy.linalg.eigh` agree to ~1e-8 - no solver-path artefact.
* **Rotary-inertia contribution** (FEM vs shear-only reference): 0.049 % (n = 1),
  0.197 % (n = 2), 0.440 % (n = 3) - all inside the 1 % gate; the full
  Timoshenko (shear+rotary) closed form bounds the FEM from below, so the
  residual is physical and shrinks if rotary inertia is added to the reference.

## 6. Failure modes, tamper scan and artifacts

* **Tamper scan** (`git diff origin/main..HEAD`): the m31595 commit `80d9c33e`
  adds **only 7 new benchmark files** (case.json / run.py / results.json /
  verdict.json / figure_freq.png / report.md / publish script), 815 insertions,
  0 deletions.  No modification to existing reference values, no loosening of
  tolerance (`REL_TOL = 0.01` == spec `rel_tol`), no test edits, no hardcoded
  `got`.  The runner compares against `closed_form_omega()` recomputed from the
  case parameters (the `REF_OMEGA` dict only feeds the verdict `ref` reporting
  field).  **No tampering found.**
* **Repro**: the exact `repro_cmd` was re-run and produced `VERDICT: PASS` with
  `results.json` byte-identical to the committed file (deterministic).
* No failure mode triggered.
* Artifacts: `benchmarks/TP-TIMOSHENKO-FREQ/case.json`, `run.py`, `results.json`,
  `verdict.json`, `audit.json`, `audit_figure_freq.png`; `docs/m31613/`.
* Ecosystem note: this audit **reused** the existing Timoshenko element and
  added an independent solver-path + finer-mesh cross-check; no new solver was
  needed.  The benchmark's only gap (a simply-supported BC wrapper) lives in the
  benchmark runner, not the production kernel - consistent with the round-1
  report.
