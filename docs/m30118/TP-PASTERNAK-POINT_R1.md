# TP-PASTERNAK-POINT — Benchmark R1 (m30118)

## Mission
Benchmark-special line (owner 2026-12-02): fix the TensorPhysics solver/case
implementation for **TP-PASTERNAK-POINT** — *Point load on an infinite ice plate
on a two-parameter Pasternak foundation: FEM center deflection vs
Hetenyi/Vlasov-Kerr Green function* — until it passes.

Previous round (agent/m30113) made **no progress** (no `finish` call, no
benchmark artifacts).  This round creates the benchmark from scratch and
verifies the existing BFS plate FEM solver against the closed-form Green
function.

## Physics
`D ∇⁴w − g_p ∇²w + k_w w = P δ(r)` for an infinite Kirchhoff plate on a
Pasternak (Winkler + shear-layer) foundation, **oscillatory regime**
`γ = g_p/√(D k_w) = 1.0 < 2` (Δ = g_p² − 4 D k_w < 0, complex-conjugate
dispersion roots).

Closed-form centre deflection (Hetényi 1946; Kerr 1975 CRREL 75-1):

    w(0) = Re[ P / (2π √Δ) · ln(a/b) ],  a=√m1, b=√m2,
    m1,m2 = (g_p ± √Δ)/(2D)

## Parameters
| quantity | value |
|---|---|
| P | 1.0e6 N |
| D | 4.675869e8 N·m |
| k_w | 10055.25 Pa/m |
| g_p | 2168341.0 N/m |
| γ | 1.000000 (oscillatory) |
| ν | 0.3 |
| domain | 200 m × 200 m |
| mesh | 90×90 BFS, graded h0=0.25 m |
| patch | Rc=0.5 m, force-normalised fan-sector (full disc) |

## Reference (4-way independent)
| path | w(0) [m] |
|---|---|
| direct cmath closed form | 0.04437726399689736 |
| `pasternak_point_load(r→0)` | 0.04437726399689736 |
| `pasternak_roots` (γ, Δ, a, b) | γ=1.000000, Δ=−1.4105e13, a=0.058974+0.034049i |
| Winkler limit γ=0 (`P l²/8D`) | 0.057648 (classical Hetényi) |

Reference `0.04437726456` confirmed to 1.3e-8 (quoted to 11 sig. digits).

## Result (gate mesh 90×90)
| | w(0) [m] | rel err |
|---|---|---|
| **FEM** | 0.044331745537 | **0.103 %** ✅ |
| **ref** | 0.04437726456 | — |

Convergence (n=60..120): 0.1026–0.1069 %, spread < 0.005 % — the residual is
dominated by the **patch-vs-point** difference (analytic disc-load w(0) for
Rc=0.5 m = 0.0443299 m, 0.107 % below the point value), not mesh resolution.
Ray profile |FEM − Green|/peak = 0.083 % on r/l ∈ [0.1, 5].

## Verdict
**PASS** (rel_tol 0.05, got 0.00103).

## Regression test
`tests/test_benchmark_tp_pasternak_point.py` — 5 tests:
1. closed-form w(0) matches reference (1e-7)
2. oscillatory-regime roots (complex-conjugate, Δ<0)
3. FEM w(0) within 5 % (and < 1 % for gate mesh)
4. FEM w(0) mesh-stable (n=60..120 all < 0.2 %)
5. Pasternak shear matrix non-trivial / vanishes for g_p=0

All 5 pass; 53 related elastic-foundation/ice-sheet tests also pass.

## Artifacts
- `benchmarks/TP-PASTERNAK-POINT/case.json`
- `benchmarks/TP-PASTERNAK-POINT/run.py`
- `benchmarks/TP-PASTERNAK-POINT/results.json`
- `benchmarks/TP-PASTERNAK-POINT/verdict.json`
- `benchmarks/TP-PASTERNAK-POINT/figures/` (3 PNG)
- `tests/test_benchmark_tp_pasternak_point.py`
