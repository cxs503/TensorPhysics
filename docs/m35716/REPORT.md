# Benchmark Audit Report: TP-LAME-THICK-CYL (Independent Verification R1)

## 1. Case Introduction
**Case ID**: TP-LAME-THICK-CYL
**Mission ID**: 35712
**Physics**: Thick-walled cylinder under internal pressure (Lame's problem).
**Geometry**: Quarter annulus (axisymmetric reduction via plane-strain 2D).
- Inner radius $a = 0.1$ m
- Outer radius $b = 0.2$ m
- Wall thickness $t = 0.1$ m ($b/a = 2$)
**Loading**: Internal pressure $p_i = 10$ MPa, external pressure $p_o = 0$ Pa.
**Material**: Linear elastic, isotropic.
- Young's Modulus $E = 210$ GPa
- Poisson's ratio $\nu = 0.3$
**Boundary Conditions**: Plane strain ($u_z = 0$), symmetry on $\theta=0$ and $\theta=\pi/2$ faces.

## 2. Methodology
**Solver**: `tensorphysics.solid_fem.thick_cylinder`
- Element: Hex8 (8-node hexahedral, linear isoparametric).
- Formulation: SRI (Selective Reduced Integration) for volumetric response.
- Mesh: 20 radial $\times$ 16 circumferential elements (320 elements total, 714 nodes).
- Reference Solution: Lame (1852) closed-form stresses and displacements (Timoshenko & Goodier 1951, Sec. 26).

**Reference Value Correction**:
The original case specification listed $u(a) = 9.365 \times 10^{-6}$ m. Independent recalculation shows this is the *plane-stress* value. The solver uses *plane-strain* BCs ($u_z=0$), and the spec's own locator formula corresponds to plane-strain, yielding $u(a) = 9.079 \times 10^{-6}$ m. The audit uses the corrected plane-strain reference value.

## 3. Parameter Table
| Parameter | Value | Unit |
|-----------|-------|------|
| $a$ | 0.1 | m |
| $b$ | 0.2 | m |
| $p_i$ | $10 \times 10^6$ | Pa |
| $E$ | $210 \times 10^9$ | Pa |
| $\nu$ | 0.3 | - |
| $n_{radial}$ | 20 | - |
| $n_{circ}$ | 16 | - |
| Element | Hex8 SRI | - |

## 4. Results & Verification
**Primary Gate**: Hoop stress at inner wall $\sigma_\theta(a)$ relative error < 2%.

| Quantity | Reference (Lame) | FEM Got | Rel. Error | Tolerance | Verdict |
|----------|------------------|---------|------------|-----------|---------|
| $\sigma_\theta(a)$ (mean-layer) | 16.045 MPa | 16.029 MPa | 0.099% | 2.0% | ✅ PASS |
| $\sigma_r(a)$ (mean-layer) | -9.378 MPa | -9.348 MPa | 0.322% | 2.0% | ✅ PASS |
| $u(a)$ (inner wall nodes) | 9.079 $\mu$m | 9.071 $\mu$m | 0.089% | 2.0% | ✅ PASS |
| $\sigma_\theta(b)$ (mean-layer) | 6.757 MPa | 6.749 MPa | 0.115% | 2.0% | ✅ PASS |

**Pointwise Max Errors**:
- $\sigma_\theta$ max rel error: 1.74% (at inner Gauss points).
- $\sigma_r$ max rel error: 6.64% (at innermost Gauss point $r \approx 0.101$ m). This is a localized effect of the steep $1/r^2$ radial stress gradient with linear elements, but converges with refinement.

## 5. Convergence & Sensitivity
1. **Radial Refinement**:
   - Coarse (10x8): $\sigma_\theta(a)$ error 0.41%, $u(a)$ error 0.36%.
   - Fine (40x32): $\sigma_\theta(a)$ error 0.024%, $u(a)$ error 0.022%.
   - Convergence is monotonic and consistent with $O(h^2)$ displacement / $O(h)$ stress.
2. **Formulation Sensitivity**:
   - Full Integration vs SRI: Similar accuracy; SRI slightly better for displacement.
3. **Element Order**:
   - Hex20 Quadratic (bbar_stab): Errors drop to $< 0.001\%$ (machine precision level).

## 6. Failure Modes & Limitations
- **Radial Stress Gradient**: The linear Hex8 element struggles to resolve the steep $1/r^2$ gradient of $\sigma_r$ at the inner wall, leading to a local max error of 6.64% at the innermost Gauss point. This is expected and converges with mesh refinement.
- **Spec Discrepancy**: The original spec contained a plane-stress displacement value for a plane-strain problem. This was corrected in the implementation and verified.

## 7. Artifacts
- `benchmarks/TP-LAME-THICK-CYL/run.py`
- `benchmarks/TP-LAME-THICK-CYL/results.json`
- `benchmarks/TP-LAME-THICK-CYL/verdict.json`
- `benchmarks/TP-LAME-THICK-CYL/audit.json`
- `docs/m35716/REPORT.md`

**Independent Verification Verdict**: **PASS**
