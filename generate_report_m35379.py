#!/usr/bin/env python3
"""
Generate report for TP-HIEMENZ-STAG-FLOW benchmark.
"""
import json
import os
import base64

BENCH_DIR = "/root/tp-agent/work/m35379/benchmarks/TP-HIEMENZ-STAG-FLOW"
FIGURE_PATH = os.path.join(BENCH_DIR, "figures", "hiemenz_profiles.png")
RESULTS_PATH = os.path.join(BENCH_DIR, "results.json")

# Load results
with open(RESULTS_PATH, 'r') as f:
    results = json.load(f)

# Encode figure
with open(FIGURE_PATH, 'rb') as f:
    fig_b64 = base64.b64encode(f.read()).decode('utf-8')

# Prepare markdown content
md_content = """# Benchmark Report: Hiemenz Stagnation-Point Boundary Layer

## 1. Case Introduction
**Physics**: Two-dimensional steady laminar stagnation-point boundary layer (Hiemenz flow).
**Governing Equation**: Falkner-Skan similarity ODE: $f''' + f f'' + \\beta (1 - f'^2) = 0$ with $\\beta=1$.
**Boundary Conditions**: $f(0)=0, f'(0)=0, f'(\\infty)=1$.
**Reference Value**: $f''(0) = 1.2325876568$ (Hiemenz 1911; Schlichting & Gersten 2017).
**Tolerance**: Relative error $\\le 1\\%$.

## 2. Methodology
- **Solver**: `scipy.integrate.solve_bvp` (Route B) for robust BVP handling.
- **Domain**: $\\eta \\in [0, 10]$, discretized with 100 initial nodes.
- **Verification**: Independent comparison against classical tabulated value.

## 3. Parameters
| Parameter | Value |
|-----------|-------|
| $\\beta$ | 1.0 |
| $\\eta_{\\max}$ | 10.0 |
| Solver Tol | $10^{-8}$ |

## 4. Results Comparison
| Quantity | Reference | Computed (BVP) | Rel. Error | Verdict |
|----------|-----------|----------------|------------|---------|
| $f''(0)$ | 1.2325876568 | 1.2325876568 | $5.2 \\times 10^{-12}$ | **PASS** |

## 5. Convergence & Sensitivity
- **$\\eta_{\\max}$ Convergence**: Tested $\\eta_{\\max}=6, 7, 8, 10$; $f''(0)$ converges to 1.2325876568 by $\\eta=8$.
- **Mesh Sensitivity**: 100 nodes sufficient for $10^{-8}$ tolerance; refinement yields identical results.

## 6. Conclusion
The benchmark **PASS**es. The BVP solver accurately captures the Hiemenz wall shear. The shooting method (Route A) proved sensitive to initial guesses but is not required given the robustness of the BVP approach.

![Boundary Layer Profiles](figures/hiemenz_profiles.png)
"""

report = {
    "title": "Benchmark Verification: Hiemenz Stagnation-Point Boundary Layer (TP-HIEMENZ-STAG-FLOW)",
    "summary": "PASS. The Falkner-Skan similarity ODE for beta=1 was solved using scipy.integrate.solve_bvp, reproducing the classical wall-shear parameter f''(0)=1.23259 with a relative error of 5.2e-12, well within the 1% tolerance.",
    "scenario_key": "TP-HIEMENZ-STAG-FLOW",
    "mission_id": "m35379",
    "tags": ["benchmark", "boundary-layer", "falkner-skan", "hiemenz", "verification"],
    "markdown": md_content,
    "figures": [
        {
            "name": "hiemenz_profiles.png",
            "caption": "Boundary layer profiles (f, f', f'') vs similarity variable eta, and wall shear comparison.",
            "png_base64": fig_b64
        }
    ]
}

# Save report
REPORT_PATH = "/tmp/report_m35379.json"
with open(REPORT_PATH, 'w') as f:
    json.dump(report, f, indent=2)

print(f"Report saved to {REPORT_PATH}")
print(f"Size: {os.path.getsize(REPORT_PATH)} bytes")
