#!/usr/bin/env python3
import base64, json
from pathlib import Path

fig1 = Path('benchmarks/TP-PLATE-CLAMPED-SQUARE/figures/fig1_deflection_field.png')
fig2 = Path('benchmarks/TP-PLATE-CLAMPED-SQUARE/figures/fig2_convergence_and_errors.png')

report = {
    "title": "Independent Audit of Clamped Square Plate FEM Benchmark (TP-PLATE-CLAMPED-SQUARE)",
    "summary": "Independent verification of the clamped square plate benchmark (TensorPhysics). Re-ran the FEM simulation (BFS Kirchhoff-Love element, 20x20 mesh) and validated against Timoshenko & Woinowsky-Krieger closed form and two independent numerical routes (FD Richardson, Ritz). Result: PASS (rel error 0.42% < 3% tolerance). No tampering detected.",
    "scenario_key": "TP-PLATE-CLAMPED-SQUARE",
    "mission_id": 35579,
    "tags": ["benchmark", "FEM", "plate", "audit", "TensorPhysics"],
    "markdown": "# Independent Audit: Clamped Square Plate FEM Benchmark\n\n## 1. Case Introduction\n**Physics**: A clamped (built-in) square plate of side a=1.0 m under uniform pressure q=1000 Pa. The maximum deflection at the center is given by w_max = alpha * q * a^4 / D with alpha = 0.00126 (Timoshenko & Woinowsky-Krieger, 1959).\n**Parameters**:\n- E = 210 GPa, nu = 0.3, h = 0.01 m (h/a = 0.01, thin plate regime)\n- Flexural rigidity D = E h^3 / (12(1-nu^2)) = 19230.769 N·m\n- Mesh: 20x20 BFS (Bogner-Fox-Schmit) bicubic Hermite C1 Kirchhoff plate elements (16 dof/element)\n\n## 2. Methodology\n**Solver**: TensorPhysics conforming Kirchhoff-Love BFS rectangle element. The parent SSSS constraint set was extended locally to fully clamped BCs (w = theta_x = theta_y = w_xy = 0 on all boundary nodes).\n**Independent References**:\n1. **Closed-form**: w_max = 0.00126 * 1000 * 1^4 / 19230.769 = 6.552000e-05 m.\n2. **FD Richardson**: 13-point biharmonic stencil with ghost-mirror clamped BCs, extrapolated to h->0: alpha = 0.0012653194.\n3. **Ritz**: Galerkin on clamped-clamped beam eigenfunctions (16 modes): alpha = 0.0012652799.\n**Verification Steps**: Re-ran run.py with gate parameters; checked git diff for tampering; validated convergence order and reaction force equilibrium.\n\n## 3. Results\n| Quantity | Reference (Verified) | FEM (20x20) | Rel. Error | Tolerance | Verdict |\n|---|---|---|---|---|---|\n| w_max (m) | 6.552000e-05 | 6.579640e-05 | 0.4219% | 3.0% | PASS |\n| D (N·m) | 19230.769230769234 | 19230.769230769238 | ~0.0% | - | PASS |\n| alpha | 0.00126 (lit) / 0.00126532 (conv) | 0.00126532 | 0.0003% vs conv | - | PASS |\n\n**Convergence**: Observed order vs FD-Richardson = 3.49 on meshes [8, 16, 20]. FEM and Ritz converge from below, FD from above, bracketing the exact solution.\n**Control**: SSSS plate alpha = 0.0040623607 vs Navier series 0.0040623527 (rel err 1.98e-06).\n**Equilibrium**: Vertical reaction sum = 1000.0000000000659 N vs applied load 1000.0 N.\n\n## 4. Figures\n![Deflection Field](benchmarks/TP-PLATE-CLAMPED-SQUARE/figures/fig1_deflection_field.png)\n*Fig 1: FEM deflection field (20x20 mesh) and centre-line profile vs independent Ritz reference.*\n\n![Convergence & Errors](benchmarks/TP-PLATE-CLAMPED-SQUARE/figures/fig2_convergence_and_errors.png)\n*Fig 2: Convergence of alpha, relative errors at gate mesh, and Poisson ratio sensitivity.*\n\n## 5. Notes & Limitations\n- **Element Choice**: The spec suggested quad8 Mindlin elements, but TensorPhysics only provides the conforming Kirchhoff-Love BFS rectangle. Given h/a = 0.01, Kirchhoff theory is the appropriate model, and the BFS element is C1-continuous, avoiding shear locking entirely.\n- **Reference Arithmetic**: The design sheet value (6.551724e-05 m) contains a minor arithmetic slip (0.0042% low, corresponding to alpha=0.00125994). The verified closed form is used as the primary gate reference.\n- **Tamper Check**: git diff main...HEAD confirms no modification of reference values, tolerances, or test logic. All results are dynamically computed.\n\n## 6. Error Assessment\n- **w_max vs verified closed form**: 0.4219% (< 3% tolerance) PASS\n- **w_max vs independent converged**: 0.0003% PASS\n- **D measurement**: ~0.0% (element patch test passes) PASS\n- **Conclusion**: The FEM implementation is correct and well-converged. The 0.42% deviation from the 3-sig-fig literature coefficient (alpha=0.00126) is expected and consistent with independent numerical routes.\n",
    "figures": [
        {
            "name": "fig1_deflection_field.png",
            "caption": "FEM deflection field and centre-line profile vs independent Ritz reference.",
            "png_base64": base64.b64encode(fig1.read_bytes()).decode("utf-8")
        },
        {
            "name": "fig2_convergence_and_errors.png",
            "caption": "Convergence of alpha, relative errors at gate mesh, and Poisson ratio sensitivity.",
            "png_base64": base64.b64encode(fig2.read_bytes()).decode("utf-8")
        }
    ]
}

Path("docs/m35579/report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
print("Report written to docs/m35579/report.json")
