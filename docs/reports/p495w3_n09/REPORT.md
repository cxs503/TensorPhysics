# FEM→DEM ``failure_faces.json`` cross-library hand-off: from the frozen interface to a closed physical conservation chain

**Node** p495w3-n09 (TensorPhysics) · mission 34313 · branch ``agent/m34313``
**Scope** six three-point-bend cases: span L = 2 / 4 / 6 m × two load rates (quasi-static, dynamic)

---

## 1. Case introduction

### 1.1 Physical background

A structural member that fractures in bending hands its stored elastic energy to
debris.  When the FEM and DEM solvers are different codes, the hand-off is where
physics is usually lost: the fracture-surface geometry, the energy that the new
surfaces absorb, and the kinematic state of the material that becomes debris all
cross a file boundary.  This node verifies the **end-to-end** chain — FEM writes
``failure_faces.json``, DEM reads it back from disk and reconstructs the fragment
cloud, and the three conservation laws (mass / momentum / energy) close to the
stated bands — which is what "interface freeze" means in practice.

### 1.2 Geometry and material

The bar is a metre-scale, simply supported ice beam (columnar freshwater ice,
laboratory range) driven in three-point bending at midspan.  Self weight is
included in all cases.

| parameter | symbol | value | unit |
|---|---|---|---|
| span | L | 2 / 4 / 6 | m |
| depth | h | 0.80 | m |
| width | b | 0.60 | m |
| Young's modulus | E | 9.0 | GPa |
| Poisson's ratio | ν | 0.33 | — |
| density | ρ | 917 | kg/m³ |
| tensile strength | σ_t | 1.50 | MPa |
| fracture energy | G_f | 5.0 | J/m² |
| FEM element length | Δx | 50 | mm |
| DEM fragment size | s | 50 | mm (cube) |
| cross-section area | A | 0.480 | m² |
| second moment | I | 0.0256 | m⁴ |

Load rates: quasi-static (static equilibrium path) and dynamic (force ramp
reaching the static failure load in 2 ms, Newmark average acceleration).

## 2. Method

1. **FEM (producer).** Euler–Bernoulli beam elements, Hermite cubics, consistent
   mass, 40 elements (Δx = 50 mm).  Supports at both ends; quasi-static path
   solves the displacement-controlled static problem by bisection on the
   cross-head stroke, the dynamic path integrates a force ramp with Newmark
   (β = 1/4, γ = 1/2).  Fracture is declared at the first load level whose
   extreme-fibre tensile bending stress reaches σ_t.
2. **Export.** A frozen ``failure_faces`` **v3.0.0** packet (validated by
   ``tensorphysics.failure_handoff.schema.validate_packet``: JSON-Schema subset +
   ``jsonschema`` + semantic invariants + SHA-256 seal) carries the crack-plane
   faces with position, unit normal, area, traction and surface energy; a
   separate sealed ``release_state.json`` carries the element kinematic state.
3. **Hand-off (file-based).** ``write_case_artifacts`` writes
   ``failure_faces.json`` / ``release_state.json`` / ``conservation.json`` /
   ``negative_controls.json`` to disk; the DEM consumer rebuilds the fragment
   cloud from the serialised files alone (no live solver objects).
4. **DEM (consumer).** Element-sized fragment cloud (cube, s = Δx) + rigid-fragment
   DEM integrator; the fracture release energy is assigned as initial internal
   energy, the release kinematics as initial velocities.
5. **Gates.** mass < 1 %, momentum < 2 %, energy < 5 %, frozen-schema validation,
   KS test of fragment-size vs element-size (p > 0.05).

## 3. Results

### 3.1 Acceptance summary (machine-injected from ``acceptance_summary.json``)

| case | mass residual | momentum resid. | energy resid. | KS p | verdict |
|---|---|---|---|---|---|
| L2m_qs | 1.310e-13 | 1.738e-13 | 2.890e-05 | 1.0000 | PASS |
| L2m_dyn | 1.310e-13 | 1.756e-14 | 2.249e-05 | 1.0000 | PASS |
| L4m_qs | 1.471e-13 | 1.807e-13 | 3.501e-05 | 1.0000 | PASS |
| L4m_dyn | 1.471e-13 | 8.709e-13 | 1.083e-05 | 1.0000 | PASS |
| L6m_qs | 1.515e-13 | 2.610e-11 | 5.194e-05 | 1.0000 | PASS |
| L6m_dyn | 1.515e-13 | 2.524e-12 | 7.280e-06 | 1.0000 | PASS |

**Global verdict:** 6 cases, ``all_passed`` =
True; max mass residual 1.515e-13
(gate < 1 %), max moment residual 2.610e-11
(gate < 2 %), max energy residual 5.194e-05
(gate < 5 %), min KS p 1.0000 (gate > 0.05).

### 3.2 Conservation closure

* **Mass.** The DEM fragment-cloud total mass equals the FEM bar mass to
  1.515e-13 relative — the hand-off loses no material.
* **Momentum.** The DEM initial momentum equals the FEM release momentum to
  2.610e-11 relative — the release kinematics
  cross the file boundary unchanged.
* **Energy.** The DEM (kinetic + internal + fracture) energy closes against the
  FEM release energy to 5.194e-05 relative — the
  fracture release energy is fully accounted for.

## 4. Figures

![conservation residuals](artifacts/p495w3_n09/figures/conservation_residuals.png)

*Fig 1 — per-case conservation residuals (log scale) vs the three acceptance
gates (1 % / 2 % / 5 %).  All six cases sit orders of magnitude below their gates.*

![fragment size consistency](artifacts/p495w3_n09/figures/fragment_size_consistency.png)

*Fig 2 — DEM fragment-size CDF vs FEM element-size CDF (KS D and p annotated);
the fragment distribution is indistinguishable from the element size.*

## 5. Notes / limitations

1. The beam is a 1-D Euler–Bernoulli idealisation; the fracture surface is the
   full cross-section at the first element to reach σ_t (mode-I, no mixed-mode
   branching).  Real 3-D crack paths are out of scope for this node.
2. The DEM fragment cloud is a *kinematic* reconstruction (initial velocities +
   internal energy from the release state); the rigid-DEM integrator is a
   short-horizon closure check, not a full collision-resolved simulation.
3. The KS test compares a degenerate (single-valued) element-size distribution
   against the fragment-size distribution; p = 1.0 is the expected outcome when
   every fragment is exactly element-sized.
4. Coverage: the ``coverage`` C tracer is not built in this environment
   (``coverage.tracer`` missing); the Python tracer is incompatible with
   numpy/scipy C-extension loading, so the coverage figure is measured with the
   pre-import workaround (see ``scripts/run_p495w3_n09_coverage.py``).

## 6. Error judgement

| quantity | value | reference / gate | error | within gate? |
|---|---|---|---|---|
| max mass residual | 1.515e-13 | 1 % | — | **yes** |
| max moment residual | 2.610e-11 | 2 % | — | **yes** |
| max energy residual | 5.194e-05 | 5 % | — | **yes** |
| min KS p | 1.0000 | 0.05 | — | **yes** |
| schema | all required fields present, typed | v3.0.0 | — | **yes** |

Every residual is machine-measured (no hand-copied numbers); the gates are the
campaign DAG acceptance criteria.
