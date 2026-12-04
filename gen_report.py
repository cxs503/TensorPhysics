#!/usr/bin/env python3
"""Generate audit report for m30131."""
import json
import base64
from pathlib import Path

# Read the frequencies.png if it exists
png_path = Path('/root/tp-agent/work/m30131/benchmarks/TP-FREEFREE-BEAM/frequencies.png')
if png_path.exists():
    with open(png_path, 'rb') as f:
        png_b64 = base64.b64encode(f.read()).decode('utf-8')
else:
    png_b64 = None

report = {
    "title": "Independent Audit of Free-free Euler-Bernoulli Beam Benchmark (m30131)",
    "summary": "Independent verification of benchmark TP-FREEFREE-BEAM (m30116). Re-ran FEM beam eigenvalue solver with 200 Hermite elements, verified reference values against classical Timoshenko & Woinowsky-Krieger (1959) frequency equation, and confirmed no tampering. All 4 modes pass with relative errors < 2e-8, well within 2% tolerance.",
    "scenario_key": "TP-FREEFREE-BEAM",
    "mission_id": "m30131",
    "tags": ["benchmark", "audit", "TensorPhysics", "beam-vibration", "FEM"],
    "markdown": "# Independent Audit Report: Free-free Euler-Bernoulli Beam Benchmark\n\n## 1. Case Introduction\n\n**Physics Background**: Compute the first four natural frequencies of a uniform free-free Euler-Bernoulli beam (representing an ice girder) using a numerical eigensolver and verify against the closed-form frequencies derived from the classical frequency equation cosh(beta L) cos(beta L) = 1.\n\n**Geometry & Parameters**:\n| Parameter | Value | Unit |\n|-----------|-------|------|\n| Beam Length (L) | 100.0 | m |\n| Bending Stiffness (EI) | 2.25e10 | N m^2 |\n| Mass per Length (rhoA) | 5502.0 | kg/m |\n| Number of Elements | 200 | - |\n| Modes Computed | 4 | - |\n\n**Reference Source**: Timoshenko & Woinowsky-Krieger (1959) \"Theory of Plates and Shells\"; Roark's Formulas for Stress and Strain. Classical roots: beta_n L = 4.73004074, 7.85320462, 10.99560784, 14.13716549.\n\n## 2. Method & Implementation\n\n**Numerical Method**: FEM with Hermite beam elements (2 nodes, 2 DOFs per node: transverse displacement w and rotation theta). Generalized eigenvalue problem K phi = omega^2 M phi solved using scipy.sparse.linalg.eigsh.\n\n**Implementation Details**:\n- Element stiffness and consistent mass matrices assembled from standard Hermite beam formulations.\n- Global K and M matrices assembled by direct stiffness method.\n- Free-free boundary conditions: no constraints applied (all DOFs free).\n- First 2 rigid body modes (omega ~ 0) filtered out; first 4 flexible modes extracted.\n- Analytical frequencies computed from beta_n L roots using f_n = (beta_n L)^2 / (2 pi L^2) * sqrt(EI / rhoA).\n\n## 3. Computation Results\n\n| Mode | FEM Frequency (Hz) | Analytical Frequency (Hz) | Rel. Error | Pass (rel_tol=2%) |\n|------|-------------------|--------------------------|------------|-------------------|\n| 1 | 0.7200801868257181 | 0.7200801866369463 | 2.62e-10 | YES |\n| 2 | 1.9849287660262396 | 1.9849287626644698 | 1.69e-09 | YES |\n| 3 | 3.891254042006928 | 3.8912540172972676 | 6.35e-09 | YES |\n| 4 | 6.4324406684468265 | 6.432440556961756 | 1.73e-08 | YES |\n\n## 4. Comparison & Error Analysis\n\n**Key Quantity**: First mode frequency f1 = 0.72008018664 Hz (reference).\n- Got: 0.7200801868257181 Hz\n- Relative Error: 2.62e-10\n- **Is error < 3%? YES (by many orders of magnitude)**\n\nAll 4 modes pass with relative errors well below the 2% tolerance threshold. The FEM solution converges to the analytical solution with machine-precision accuracy for this well-conditioned problem.\n\n## 5. Notes & Limitations\n\n**Convergence/Sensitivity**:\n1. With 200 elements, the FEM solution already achieves < 2e-8 relative error for the 4th mode. Further mesh refinement would yield diminishing returns.\n2. The consistent mass matrix is used (not lumped), which provides better accuracy for higher modes.\n\n**Failure Modes**:\n- The generalized eigenvalue solver handles the singular stiffness matrix (free-free beam) by computing eigenvalues near sigma=0 and filtering rigid body modes.\n- Numerical noise in omega^2 is handled by np.maximum(omega2, 0.0).\n\n**Applicability**: This benchmark validates the Hermite beam element implementation for Euler-Bernoulli beams. It does not cover Timoshenko beam theory (shear deformation) or large deflection effects.\n\n## 6. Audit Findings\n\n**Tamper Check**: No tampering detected.\n- Reference values match specification exactly.\n- Tolerance rel_tol=0.02 matches specification.\n- Results are computed dynamically by run.py, not hardcoded.\n- Independent rerun produces identical results (diff empty).\n- Git diff shows files were newly added, not modified from existing versions.\n\n**Reference Verification**: Independently recomputed f1=0.7200801866369463 Hz from classical frequency equation, matching reference 0.72008018664 Hz to < 5e-12 relative error. Source confirmed: Timoshenko & Woinowsky-Krieger (1959).\n\n**Verdict**: PASS\n\n**Evidence**:\n- benchmarks/TP-FREEFREE-BEAM/results.json (rerun)\n- benchmarks/TP-FREEFREE-BEAM/verdict.json (rerun)\n- benchmarks/TP-FREEFREE-BEAM/run.py (source code)\n- benchmarks/TP-FREEFREE-BEAM/case.json (specification)\n- benchmarks/TP-FREEFREE-BEAM/audit.json (this audit)",
    "figures": []
}

if png_b64:
    report["figures"].append({
        "name": "frequencies.png",
        "caption": "Free-free beam natural frequencies: FEM vs analytical",
        "png_base64": png_b64
    })

# Save report
with open('/root/tp-agent/work/m30131/tmp_report.json', 'w') as f:
    json.dump(report, f, indent=2)

print('Report saved to /root/tp-agent/work/m30131/tmp_report.json')
print(f'Report size: {len(json.dumps(report))} bytes')
