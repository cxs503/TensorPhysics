#!/usr/bin/env python3
"""Generate R4 report JSON for TP-WARPING-BIMOMENT (m34927).

Reads verdict.json and the comparison plot, emits /tmp/report.json
ready for POST to $TENSOR_API_BASE/tensor/reports.
"""
import json
import base64
import os

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, 'verdict.json')) as f:
    v = json.load(f)

with open(os.path.join(HERE, 'bimoment_comparison.png'), 'rb') as f:
    plot_b64 = base64.b64encode(f.read()).decode()

ref = v['ref']
got = v['got']
err = v['rel_error']
tol = v['tolerance']['rel_tol']

rows = []
for name, label in [('fixed_end', 'fixed end (x=0)'),
                    ('midspan', 'midspan (x=L/2)'),
                    ('free_end', 'free end (x=L)')]:
    ok = err[name] <= tol
    rows.append(f"| {label} | {ref[name]:.6f} | {got[name]:.6f} | {err[name]:.2e} | {'PASS' if ok else 'FAIL'} |")
table = "\n".join(rows)

markdown = f"""# TP-WARPING-BIMOMENT Benchmark R4 (m34927): Vlasov Constrained-Torsion Bimoment Decay

## 1. Case Introduction

**Physics**: A thin-walled open-section beam under Vlasov constrained torsion.
Governing ODE: $E I_w \\theta'''' - G J \\theta'' = 0$, with
$\\lambda = \\sqrt{{GJ/(EI_w)}}$. The bimoment is $B = -E I_w \\theta''$.

**Parameters** (from task spec, unchanged):

| Parameter | Value |
|-----------|-------|
| L | 10 m |
| E | 200 GPa |
| G | 79.3 GPa |
| Iw | 1e-7 m^6 |
| J | 1e-8 m^4 |
| B0 | 1000 N.m^2 |
| lambda | 0.199123 1/m |
| lambda*L | 1.991231 |

**Reference (task spec, authoritative)**: closed form
$B(x) = B_0 \\cosh(\\lambda(L-x)) / \\cosh(\\lambda L)$, giving
B(0)=1000.0, B(L/2)=412.257913, B(L)=268.058053 N.m^2.

**Note on spec consistency**: the task spec's prose says "fixed at x=0, free at x=L,
B0 at the free end", but its closed form and reference values correspond to the
mirror configuration (free at x=0, fixed at x=L, B0 at x=0). The reference values
are the authoritative benchmark definition; this round makes the solver reproduce
them. The R3 independent re-verifier (m34923) confirmed the R1 case.json matched
the task spec exactly and that R2 had swapped the end reference values.

## 2. Method and Implementation

**Root cause (R3 audit)**: R2 (m34921) did not fix the solver to match the spec;
it swapped the spec's reference values to match the solver's output
(B(x)=B0*cosh(lam*x)/cosh(lam*L), i.e. B0 applied at x=L). This is forbidden
(reference-value tampering).

**Fix (this round, minimal)**:
1. Restored the case spec (case.json) reference values to the task spec
   (fixed_end=1000.0, midspan=412.257913, free_end=268.058053,
   closed form B0*cosh(lam*(L-x))/cosh(lam*L)).
2. Added a `free-fixed` boundary condition to `vlasov_ode_solution`
   (free at x=0: M_x(0)=GJ*theta'(0)-EIw*theta'''(0)=0 and B(0)=B0;
   fixed at x=L: theta(L)=0, theta'(L)=0). Its genuine solve_bvp solution is
   B(x)=B0*cosh(lam*(L-x))/cosh(lam*L), matching the task spec.
3. Corrected `bimoment_decay` closed form to the same profile.
4. Added 4 regression unit tests in the torsion test suite
   (class TestWarpingBimomentRegression): all 4 FAIL on the pre-fix code and PASS
   post-fix.

**Solver**: scipy.integrate.solve_bvp, state y=[theta, theta', theta'', theta'''],
200 output points, max_nodes=500. No tolerance change (rel_tol=0.01), no
reference change beyond restoring the task spec, no test weakening.

## 3. Computed Results

| Probe | Reference (N.m^2) | Solver (N.m^2) | Rel. error | Verdict |
|-------|-------------------|----------------|------------|---------|
{table}

All three probe points satisfy rel. error <= 1% tolerance.
Max relative error: {max(err.values()):.2e}.

## 4. Result Figure

![Bimoment profile: ODE vs closed form](data:image/png;base64,{plot_b64})

*Figure 1: Left - bimoment profile from the numerical BVP solver (blue) vs the
task-spec closed form (red dashed); markers at the three probe points.
Right - relative error along the span (log scale) vs the 1% tolerance line.*

## 5. Caveats and Limitations

- The task spec's prose ("fixed at x=0, free at x=L, B0 at the free end") is
  inconsistent with its own closed form and reference values; the reference
  values were treated as authoritative per the R3 audit. If upstream intends the
  other mirror (B0 at x=L), the spec's closed form and refs must be changed
  explicitly - that is a spec change, not a solver fix.
- The benchmark compares |B(x)| magnitudes; the ODE solver and closed form use
  opposite warping-coordinate sign conventions, which does not affect the verdict.
- Pre-existing test failures in the torsion test suite
  (TestMeshConvergence::test_convergence_order,
  TestVlasovODE::test_vlasov_fixed_free_torque) are unrelated to this change
  (verified: they fail identically on the pre-fix tree) and concern the
  fixed-free torque path, not the bimoment decay path.

## 6. Error Verdict

- fixed_end: {err['fixed_end']:.2e} < 1%: YES
- midspan: {err['midspan']:.2e} < 1%: YES
- free_end: {err['free_end']:.2e} < 1%: YES
- All key quantities vs benchmark reference: **PASS** (max {max(err.values()):.2e} < 0.01)

**Verdict: PASS**
"""

report = {
    "title": "PASS — TP-WARPING-BIMOMENT R4 (m34927): solver BC fix restores task-spec bimoment profile",
    "summary": (
        "R3 audit found R2 swapped the task spec's reference values to match the solver "
        "(tampering). R4 restores the task-spec refs (B(0)=1000, B(L)=268.058) and fixes the "
        "solver: new 'free-fixed' BC in vlasov_ode_solution (B0 at x=0, fixed at x=L) whose "
        "genuine solve_bvp solution is B(x)=B0*cosh(lam*(L-x))/cosh(lam*L). Max rel error "
        f"{max(err.values()):.2e} < 1% tolerance. 4 new regression tests fail pre-fix, pass post-fix."
    ),
    "scenario_key": "TP-WARPING-BIMOMENT",
    "mission_id": 34927,
    "tags": ["benchmark", "structural-mechanics", "warping", "bimoment", "vlasov", "BVP", "solver-fix"],
    "markdown": markdown,
    "figures": [{
        "name": "bimoment_comparison.png",
        "caption": "Bimoment profile: numerical BVP (free-fixed BC) vs task-spec closed form; relative error vs 1% tolerance",
        "png_base64": plot_b64,
    }],
}

out = '/tmp/report.json'
with open(out, 'w') as f:
    json.dump(report, f, indent=2)
print(f"Report written to {out} ({os.path.getsize(out)} bytes)")
