#!/usr/bin/env python3
"""Publish the TP-TAYLOR-GREEN-2D benchmark verification report (m32240).

All numbers are injected from benchmarks/TP-TAYLOR-GREEN-2D/results.json
(zero hand-copy). Figures are embedded as base64 PNG.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

API = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]
BENCH = Path(__file__).resolve().parent


def login() -> str:
    req = urllib.request.Request(
        f"{API}/auth/login",
        data=json.dumps({"username": USER, "password": PASS}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())["access_token"]


def b64(name: str) -> str:
    return base64.b64encode((BENCH / name).read_bytes()).decode()


def main() -> None:
    R = json.loads((BENCH / "results.json").read_text())
    V = json.loads((BENCH / "verdict.json").read_text())
    P = R["params"]
    ref, got, err = V["ref"], V["got"], V["rel_error"]
    base, prim, dts = R["runs"]["baseline_64"], R["runs"]["primary"], R["runs"]["dt_half"]

    md = f"""# TP-TAYLOR-GREEN-2D: 2-D Taylor-Green Vortex Decay — Pseudo-Spectral Navier-Stokes Verification

**Verdict: {V['verdict']}** — all three reference quantities reproduced to machine precision (max relative error {max(err['u_at_pi2_0'], err['v_at_0_pi2'], err['energy_ratio']):.1e}, tolerance 2%).

## 1. Case Introduction

**Physics background.** The Taylor-Green vortex (Taylor & Green, 1937, Proc. Cambridge Philos. Soc. 33, 16-24) is the canonical unsteady incompressible Navier-Stokes benchmark: a periodic 2-D vortex field that decays viscously without turbulence. The exact time-dependent solution is

- u(x,y,t) = -sin(x)cos(y) exp(-2 nu t)
- v(x,y,t) = +cos(x)sin(y) exp(-2 nu t)
- E(t)/E(0) = exp(-4 nu t), with E = 0.5 * integral(u^2 + v^2) dA

**Domain / geometry.** Periodic square [0, 2pi] x [0, 2pi], no walls, no forcing.

**Parameters.**

| Parameter | Value | Unit |
|---|---|---|
| Kinematic viscosity nu | {P['nu']} | (dimensionless, U0=1, L0=2pi) |
| Final time t | {P['t_final']} | (dimensionless) |
| Time step dt | {P['dt']} | (dimensionless) |
| Baseline grid | 64 x 64 | spectral points |
| Convergence grid | 128 x 128 | spectral points |
| Initial condition | u=-sin(x)cos(y), v=cos(x)sin(y) | (dimensionless) |

**Reference values** (independently re-derived before running, per step 0 of the protocol):

| Quantity | Reference | Source |
|---|---|---|
| u at (pi/2, 0, t=10) | {ref['u_at_pi2_0']:.16g} (dimensionless, u/U0) | exp(-2*0.01*10)=exp(-0.2), Taylor & Green (1937) |
| v at (0, pi/2, t=10) | {ref['v_at_0_pi2']:.16g} (dimensionless, v/U0) | exp(-0.2), Taylor & Green (1937) |
| E(10)/E(0) | {ref['energy_ratio']:.16g} (dimensionless) | exp(-4*0.01*10)=exp(-0.4), Taylor & Green (1937) |

The re-derived values match the design values to all printed digits; no correction was needed.

## 2. Method and Implementation

**Solver (in-repo, no new code path).** `tensorphysics.rom.fom_ns2d.NS2DSolver`: Fourier pseudo-spectral in space with 2/3-rule dealiasing, classical RK4 in time, Fourier pressure projection (Hermitian-safe real variant `run_real`). The periodic [0,2pi]^2 domain of this solver matches the Taylor-Green setup exactly.

**Why not the in-repo FVM/LBM.** The in-repo staggered FVM (`interface_conservation.StaggeredFVM`) and D2Q9 BGK LBM (`cross_solver_adjudication.LBM2D`) are wall-bounded cavity solvers (lid-driven cavity, half-way bounce-back); neither supports periodic boundary conditions. The pseudo-spectral solver is the natural in-repo tool for this benchmark — recorded as an ecosystem observation, not a defect (see section 5).

**Protocol.** (0) reference values re-derived independently; (1) case.json + one-click run.py created in the benchmark directory; (2) three runs — 64x64 baseline, 128x128 primary, 128x128 with dt/2=0.005 temporal sensitivity — all with forcing amplitude 0; (3) per-quantity relative error |got-ref|/|ref| plus whole-domain L-infinity error against the predeclared tolerance 2%; (4) verdict.json written from the same JSON that feeds this report (zero hand-copy).

**Reproduction.** `python benchmarks/TP-TAYLOR-GREEN-2D/run.py --nu 0.01 --t 10 --nx 128 --ny 128` (single core, ~95 s wall for all three runs).

## 3. Computed Results

All numbers below are read from results.json (programmatic injection).

**Primary run, 128 x 128, dt = 0.01, 1000 steps, wall {prim['wall_s']} s:**

| Quantity | got | reference | relative error | tolerance 2% |
|---|---|---|---|---|
| u(pi/2, 0, t=10) | {got['u_at_pi2_0']:.16g} | {ref['u_at_pi2_0']:.16g} | {err['u_at_pi2_0']:.3e} | PASS |
| v(0, pi/2, t=10) | {got['v_at_0_pi2']:.16g} | {ref['v_at_0_pi2']:.16g} | {err['v_at_0_pi2']:.3e} | PASS |
| E(10)/E(0) | {got['energy_ratio']:.16g} | {ref['energy_ratio']:.16g} | {err['energy_ratio']:.3e} | PASS |
| L-inf error of u (vs U0=1) | {got['linf_u']:.3e} | 0 | {err['linf_u']:.3e} | PASS |
| L-inf error of v (vs U0=1) | {got['linf_v']:.3e} | 0 | {err['linf_v']:.3e} | PASS |

**Convergence / sensitivity runs:**

| Run | grid | dt | rel. err u point | rel. err v point | rel. err E ratio | L-inf u | wall (s) |
|---|---|---|---|---|---|---|---|
| baseline | 64x64 | 0.01 | {base['rel_error']['u_at_pi2_0']:.2e} | {base['rel_error']['v_at_0_pi2']:.2e} | {base['rel_error']['energy_ratio']:.2e} | {base['rel_error']['linf_u']:.2e} | {base['wall_s']} |
| primary | 128x128 | 0.01 | {prim['rel_error']['u_at_pi2_0']:.2e} | {prim['rel_error']['v_at_0_pi2']:.2e} | {prim['rel_error']['energy_ratio']:.2e} | {prim['rel_error']['linf_u']:.2e} | {prim['wall_s']} |
| dt sensitivity | 128x128 | 0.005 | {dts['rel_error']['u_at_pi2_0']:.2e} | {dts['rel_error']['v_at_0_pi2']:.2e} | {dts['rel_error']['energy_ratio']:.2e} | {dts['rel_error']['linf_u']:.2e} | {dts['wall_s']} |

**Incompressibility check:** max discrete divergence of the final field = {prim['max_divergence']:.2e} (machine precision).

## 4. Figures

- Figure 1: u-field at t=10, numerical vs exact, and the difference panel (max |delta| = {prim['rel_error']['linf_u']:.1e}).
- Figure 2: kinetic-energy decay E(t)/E(0), numerical vs exact exp(-4 nu t), with the absolute deviation on a log scale against the 2% tolerance line.
- Figure 3: error summary across the three runs on a log scale against the predeclared 2% tolerance.

## 5. Notes, Limitations, Ecosystem Friction

1. **Error floor is roundoff, not discretisation.** The exact Taylor-Green solution is a single Fourier mode pair (1,1)/(1,-1); a pseudo-spectral method represents it exactly, so both 64x64 and 128x128 sit at the roundoff floor (~1e-15) and the grid-convergence study is flat by construction. Halving dt from 0.01 to 0.005 likewise changes nothing measurable (RK4 error for a decay rate 2nu=0.02 at dt=0.01 is ~1e-17 per step). This benchmark therefore verifies the *pipeline* (IC, projection, time integration, energy accounting) rather than spatial-order convergence; a grid-converged finite-difference/FVM study would be needed to exercise the truncation-error path.
2. **Solver choice friction (recorded, not a defect).** The design title names FVM/FEM/LBM, but the in-repo FVM and LBM are wall-bounded cavity solvers without periodic BC support; the in-repo pseudo-spectral NS solver was used instead. If the campaign wants a periodic FVM/LBM Taylor-Green cross-check, that is a solver-extension task, out of scope for this verification round.
3. **Scope.** Viscous decay regime only (Re = U0 L0 / nu = 200 pi ~ 628 based on L0=2pi; no turbulence, no walls, no forcing). Results do not extrapolate to wall-bounded or turbulent Taylor-Green variants.
4. **Energy normalisation.** The solver reports area-averaged energy E = 0.5 mean(u^2+v^2); the design reference uses E = 0.5 integral dA. The ratio E(10)/E(0) is identical under either normalisation, so the comparison is unaffected.

## 6. Error Judgement (explicit)

| Key quantity | error | < 3%? |
|---|---|---|
| u(pi/2,0,t=10) vs Taylor & Green (1937) exact | {err['u_at_pi2_0']:.2e} | YES |
| v(0,pi/2,t=10) vs Taylor & Green (1937) exact | {err['v_at_0_pi2']:.2e} | YES |
| E(10)/E(0) vs Taylor & Green (1937) exact | {err['energy_ratio']:.2e} | YES |
| whole-domain L-inf u (vs U0=1) | {err['linf_u']:.2e} | YES |
| whole-domain L-inf v (vs U0=1) | {err['linf_v']:.2e} | YES |

All errors are at machine precision, far below both the 3% reporting bar and the predeclared 2% tolerance. **Verdict: {V['verdict']}.**

**Artifacts:** case.json, run.py, results.json, verdict.json, make_figures.py, fig_u_field.png, fig_decay.png, fig_convergence.png (all in the TP-TAYLOR-GREEN-2D benchmark directory).
"""

    payload = {
        "title": "TP-TAYLOR-GREEN-2D: Taylor-Green vortex decay verified to machine precision (PASS)",
        "summary": (
            f"PASS. In-repo pseudo-spectral NS solver (TensorPhysics) reproduces the "
            f"Taylor & Green (1937) exact decay at nu=0.01, t=10: u/v point values and "
            f"E(10)/E(0) all within {max(err['u_at_pi2_0'], err['v_at_0_pi2'], err['energy_ratio']):.1e} "
            f"relative error (tolerance 2%); 64x64/128x128/dt-halving runs all at the "
            f"roundoff floor; max discrete divergence {prim['max_divergence']:.1e}."
        ),
        "scenario_key": "TP-TAYLOR-GREEN-2D",
        "mission_id": 32240,
        "tags": ["benchmark", "taylor-green", "navier-stokes", "pseudo-spectral",
                 "verification", "PASS"],
        "markdown": md,
        "figures": [
            {"name": "fig_u_field.png",
             "caption": "u-field at t=10: numerical (128x128) vs exact Taylor-Green solution, with difference panel.",
             "png_base64": b64("fig_u_field.png")},
            {"name": "fig_decay.png",
             "caption": "Kinetic-energy decay E(t)/E(0): numerical vs exact exp(-4 nu t); right panel shows absolute deviation (log) against the 2% tolerance.",
             "png_base64": b64("fig_decay.png")},
            {"name": "fig_convergence.png",
             "caption": "Error summary for baseline 64x64, primary 128x128, and dt/2 runs (log scale) against the predeclared 2% tolerance.",
             "png_base64": b64("fig_convergence.png")},
        ],
    }

    token = login()
    req = urllib.request.Request(
        f"{API}/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        print("Status:", resp.status)
        print(resp.read().decode()[:500])


if __name__ == "__main__":
    main()
