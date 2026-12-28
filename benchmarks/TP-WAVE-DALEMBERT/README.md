# TP-WAVE-DALEMBERT — 1-D Linear Wave Equation: Finite-Difference vs Exact d'Alembert Solution

**Code**: `TP-WAVE-DALEMBERT` · **Domain**: TensorPhysics (wave propagation / CFL stability)
**Status**: ✅ PASS (independently verified, m32647 audit; re-landed as formal benchmark case m32652)

## 1. Problem

Solve the 1-D linear wave equation

```
u_tt = c^2 u_xx   on [0, L],  c = 1.0,  L = 1.0
```

with **fixed ends** `u(0,t) = u(1,t) = 0` and initial conditions
`u(x,0) = sin(pi x/L)`, `u_t(x,0) = 0`.

The **exact d'Alembert solution** of this standing wave is

```
u(x,t) = sin(pi x/L) cos(pi c t/L)
```

and the **total mechanical energy**

```
E = 0.5 * int_0^L (u_t^2 + c^2 u_x^2) dx = pi^2 c^2 / (4L) = pi^2/4 = 2.4674011
```

is exactly conserved for the linear wave equation. This is a canonical
wave-propagation and CFL-stability benchmark: a correct finite-difference
scheme must (a) reproduce the d'Alembert field to within tolerance and
(b) keep the discrete energy drift small over `t in [0,1]`.

## 2. Method

- **Space**: central 2nd-order finite difference, `nx+1` points on `[0,L]`.
- **Time**: leapfrog (2nd-order) with `u_t(x,0)=0` handled by a one-step
  Taylor expansion `u^1 = u^0 + 0.5*cfl^2*(u_{i+1}-2u_i+u_{i-1})`.
- **CFL**: `cfl = c*dt/dx = 0.5` (stable, below the leapfrog limit 1.0).
- **Baseline grid**: `nx = 400` (`dx = 0.0025`, `dt = 0.00125`, 800 steps to `t=1.0`).
- **Convergence**: `nx = 200 / 400 / 800`, same CFL, Richardson order estimate.

## 3. Parameter Table

| Parameter | Value | Meaning |
|---|---|---|
| `L` | 1.0 | domain length (m) |
| `c` | 1.0 | wave speed (m/s) |
| `bc` | `u(0,t)=u(1,t)=0` | fixed ends |
| `ic` | `u(x,0)=sin(pi x)`, `u_t(x,0)=0` | initial condition |
| `nx` | 400 (baseline); 200/800 (convergence) | number of cells |
| `cfl` | 0.5 | CFL number |
| `t_final` | 1.0 | final time (s) |
| `scheme` | central 2nd-order space + leapfrog time | discretization |

## 4. Reference Values (with sources)

| Quantity | Reference | Source / Locator |
|---|---|---|
| `u(0.5, t=0.5)` | `0` (exact `6.123233995736766e-17`) | d'Alembert `u=sin(pi x/L) cos(pi c t/L)`; `sin(pi/2) cos(pi/2) = 1*0 = 0` |
| `u(0.5, t=1)` | `-1` | d'Alembert exact; `sin(pi/2) cos(pi) = 1*(-1) = -1` |
| `E(t=0)` | `2.4674011002723395` (J per unit rho) | exact energy `E = pi^2 c^2/(4L) = pi^2/4 = 2.4674011003` |

**Tolerance**: `rel_tol = 0.02` (2%) on max relative error of `u` vs d'Alembert
and on relative energy drift over `t in [0,1]`.

## 5. Results — ref vs got (nx=400, CFL=0.5)

| Quantity | Reference | Got | Rel. error | ✅/❌ |
|---|---|---|---|---|
| `u(0.5, 0.5)` | `0` | `3.027959621828462e-06` | `3.0279596217672298e-06` | ✅ < 2% |
| `u(0.5, 1.0)` | `-1` | `-0.9999999999816679` | `1.8332113604913047e-11` | ✅ < 2% |
| `E_final` | `2.4674011002723395` | `2.46472261480328` | `energy_drift = 1.0855492723756746e-03` | ✅ < 2% |
| `L2 rel error` (full field) | — | — | `7.68682570582678e-06` | ✅ < 2% |

**Verdict**: `PASS` — all 4 acceptance criteria within `rel_tol = 0.02`;
`max_rel_error = 1.0855492723756746e-03`.

## 6. Convergence / Sensitivity

| `nx` | L2 rel error | Energy drift |
|---|---|---|
| 200 | `3.065192352759211e-05` | `1.007756640192732e-02` |
| 400 | `7.68682570582678e-06` | `5.019494880543741e-03` |
| 800 | `1.9246830672471435e-06` | `2.504886600848805e-03` |

- **Observed order**: `p_200_400 = -1.9955177497895316`,
  `p_400_800 = -1.99776705621144` — magnitude ≈ **2.0**, confirming
  2nd-order convergence of the central-difference + leapfrog scheme
  (the negative sign is a ratio-convention artifact: `log(err_200/err_400)/log(200/400)`).
- **Energy drift** decreases with grid refinement (`1.0e-2 → 2.5e-3`),
  as expected for the leapfrog scheme — the discrete energy is conserved
  to the truncation-error level, i.e. CFL-stable propagation.

## 7. Reproduction

```bash
# one-shot run (writes result.json + artifacts/results.json + field_data.json)
python benchmarks/TP-WAVE-DALEMBERT/run.py --L 1 --c 1 --t 1 --nx 400 --cfl 0.5

# with convergence study (200/400/800)
python benchmarks/TP-WAVE-DALEMBERT/run.py --L 1 --c 1 --t 1 --nx 400 --cfl 0.5 --grids 200 400 800

# regenerate figures
python benchmarks/TP-WAVE-DALEMBERT/make_figs.py
```

**Runtime**: ~0.6 s (single run, 400 cells / 800 steps); ~1 s with the
convergence sweep — well under the 10-min local limit; no cluster needed.

## 8. Figures / Artifacts

- `artifacts/TP-WAVE-DALEMBERT/fig01_final_state.png` — numerical vs exact
  d'Alembert field at `t=1.0` (with `u(0.5)` markers).
- `artifacts/TP-WAVE-DALEMBERT/fig02_energy.png` — numerical energy history
  vs exact `E = pi^2/4` (conservation check).
- `artifacts/TP-WAVE-DALEMBERT/fig03_convergence.png` — L2 relative error vs
  `nx` on log-log scale with `O(dx^2)` / `O(dx)` reference lines.
- `artifacts/TP-WAVE-DALEMBERT/results.json` — full machine-readable result.
- `artifacts/TP-WAVE-DALEMBERT/field_data.json` — field + energy history for plotting.
- `result.json` — schema-aligned result (TensorBench `benchmark-result.schema.json`).
- `verdict.json` / `audit.json` — independent-verification records (m32631 / m32647).

## 9. Limitations

- 1-D scalar linear wave only; no nonlinearity, damping, or source terms.
- Fixed-end (Dirichlet) boundary conditions only; no radiation/absorbing BCs.
- Energy is the **discrete** `0.5*sum((u_t^2 + c^2 u_x^2)*dx)`; it converges to
  the exact `pi^2/4` at truncation-error rate, not to machine precision.
- `u(0.5, 0.5)` reference is exactly 0; the reported relative error uses the
  absolute error fallback (`3.0e-6`) since the exact value is below `1e-15`.
- Convergence order is estimated on 3 grids (200/400/800) at fixed CFL;
  a wider grid range would tighten the order estimate.
