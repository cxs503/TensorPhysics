#!/usr/bin/env python3
"""Independent re-verification for TP-TAYLOR-GREEN-2D (review round, m32255).

This script does NOT import or reuse the benchmark's run.py measurement path.
It independently:
  1. re-derives the reference values from first principles (exp(-2 nu t),
     exp(-4 nu t)) and checks the Taylor-Green advection-cancellation identity
     (u.grad)u == 0 on the exact field, which is what makes the pure viscous
     decay an exact solution of the *nonlinear* NS equations;
  2. instantiates a fresh NS2DSolver, initialises it with the Taylor-Green IC,
     advances to t=10, and measures u(pi/2,0), v(0,pi/2), the whole-domain
     L-inf error and the energy-decay ratio;
  3. writes an independent JSON record (independent_results.json) with the
     measured values and relative errors, for the audit to bind to.

Reference: Taylor & Green (1937), Proc. Cambridge Philos. Soc. 33, 16-24.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorphysics.rom.fom_ns2d import NS2DSolver  # noqa: E402

NU = 0.01
T_FINAL = 10.0
DT = 0.01
NX = NY = 128
L = 2.0 * math.pi

# ---------------------------------------------------------------------------
# 1. Reference values from first principles (independent of run.py)
# ---------------------------------------------------------------------------
dec_u = math.exp(-2.0 * NU * T_FINAL)          # exp(-0.2)
dec_E = math.exp(-4.0 * NU * T_FINAL)          # exp(-0.4)
ref_u = -math.sin(math.pi / 2.0) * math.cos(0.0) * dec_u   # -0.8187307530779818
ref_v = math.cos(0.0) * math.sin(math.pi / 2.0) * dec_u    # +0.8187307530779818
ref_ratio = dec_E                                          # 0.6703200460356393

# Exact-solution residual check on the TG field (independent of run.py).
# The Taylor-Green vortex is an exact solution of the *nonlinear* NS
# equations: the velocity advection (u.grad)u = sin(x)cos(x) e^{-4nu t} is
# balanced by the pressure gradient dp/dx = -sin(x)cos(x) e^{-4nu t} (with
# p = -0.25(cos(2x)+cos(2y)) e^{-4nu t}), and the vorticity advection
# (u.grad)omega is identically zero, so the decay is purely viscous.
# We verify the full NS residual  R = du/dt + (u.grad)u + grad(p) - nu lapl(u)
# is zero to machine precision on the exact field.
x = np.linspace(0.0, L, NX, endpoint=False)
y = np.linspace(0.0, L, NY, endpoint=False)
X, Y = np.meshgrid(x, y, indexing="ij")
u0 = -np.sin(X) * np.cos(Y)
v0 = np.cos(X) * np.sin(Y)
# vorticity advection (u.grad)omega, omega = dv/dx - du/dy = -2 sin(x) sin(y)
omega = -2.0 * np.sin(X) * np.sin(Y)
adv_omega = u0 * (-2.0 * np.cos(X) * np.sin(Y)) + v0 * (-2.0 * np.sin(X) * np.cos(Y))
# full NS residual at t=0 with the TG pressure that enforces
# incompressibility:  grad(p) = -[du/dt + (u.grad)u - nu lapl(u)]
#   =>  dp/dx = -sin(x)cos(x), dp/dy = -sin(y)cos(y)  (p = 0.25(cos2x+cos2y))
# and du/dt = +2 nu sin(x)cos(y) (from u = -sin(x)cos(y) e^{-2nu t}).
adv_u = u0 * (-np.cos(X) * np.cos(Y)) + v0 * (np.sin(X) * np.sin(Y))
adv_v = u0 * (-np.sin(X) * np.sin(Y)) + v0 * (np.cos(X) * np.cos(Y))
lapl_u = 2.0 * np.sin(X) * np.cos(Y)          # lapl(u) = 2 sin(x)cos(y)
lapl_v = -2.0 * np.cos(X) * np.sin(Y)         # lapl(v) = -2 cos(x)sin(y)
dudt = 2.0 * NU * np.sin(X) * np.cos(Y)       # du/dt at t=0
dvdt = -2.0 * NU * np.cos(X) * np.sin(Y)      # dv/dt at t=0
dpdx = -np.sin(X) * np.cos(X)                 # analytic dp/dx
dpdy = -np.sin(Y) * np.cos(Y)                 # analytic dp/dy
res_u = dudt + adv_u + dpdx - NU * lapl_u
res_v = dvdt + adv_v + dpdy - NU * lapl_v
res_max = float(max(np.max(np.abs(res_u)), np.max(np.abs(res_v))))
adv_omega_max = float(np.max(np.abs(adv_omega)))

# ---------------------------------------------------------------------------
# 2. Fresh solver run (independent measurement path)
# ---------------------------------------------------------------------------
solver = NS2DSolver(nx=NX, ny=NY, Lx=L, Ly=L, nu=NU,
                    forcing_amp=0.0, dealias=True)
solver.initialize(u0.copy(), v0.copy())

su, sv, times, energies = solver.run_real(T_FINAL, DT, save_interval=10)
u_end, v_end = su[-1], sv[-1]

u_ex = -np.sin(X) * np.cos(Y) * dec_u
v_ex = np.cos(X) * np.sin(Y) * dec_u

# Point probes at the design locators
iu = int(round((math.pi / 2.0) / L * NX)) % NX
jv = int(round((math.pi / 2.0) / L * NY)) % NY
u_pt = float(u_end[iu, 0])
v_pt = float(v_end[0, jv])

# Whole-domain L-inf (dimensionless, U0 = 1)
linf_u = float(np.max(np.abs(u_end - u_ex)))
linf_v = float(np.max(np.abs(v_end - v_ex)))

# Energy decay ratio
e0 = float(energies[0])
e_end = float(energies[-1])
ratio = e_end / e0

# Max discrete divergence
max_div = float(solver.compute_divergence())

# ---------------------------------------------------------------------------
# 3. Relative errors and record
# ---------------------------------------------------------------------------
def rel_err(got, ref):
    return abs(got - ref) / abs(ref)

record = {
    "mission_id": 32255,
    "role": "independent_review",
    "solver": "tensorphysics.rom.fom_ns2d.NS2DSolver (pseudo-spectral, RK4, "
              "2/3 dealias, run_real)",
    "params": {"nu": NU, "t_final": T_FINAL, "dt": DT, "nx": NX, "ny": NY,
               "domain": "[0,2pi]x[0,2pi] periodic"},
    "ref": {
        "u_at_pi2_0": ref_u,
        "v_at_0_pi2": ref_v,
        "energy_ratio": ref_ratio,
        "source": "Taylor & Green (1937), Proc. Cambridge Philos. Soc. 33, "
                  "16-24; exact solution u=-sin(x)cos(y)e^{-2nu t}, "
                  "v=cos(x)sin(y)e^{-2nu t}, E(t)/E(0)=e^{-4nu t}",
    },
    "got": {
        "u_at_pi2_0": u_pt,
        "v_at_0_pi2": v_pt,
        "energy_ratio": ratio,
        "linf_u": linf_u,
        "linf_v": linf_v,
        "max_divergence": max_div,
    },
    "rel_error": {
        "u_at_pi2_0": rel_err(u_pt, ref_u),
        "v_at_0_pi2": rel_err(v_pt, ref_v),
        "energy_ratio": rel_err(ratio, ref_ratio),
        "linf_u": linf_u,
        "linf_v": linf_v,
    },
    "ns_residual_max": res_max,
    "vorticity_advection_max": adv_omega_max,
    "tolerance": {"rel_tol": 0.02,
                  "quantity": "max relative error of u,v over the whole "
                              "domain at t=10 (and energy decay ratio)"},
    "verdict": "PASS" if all([
        rel_err(u_pt, ref_u) <= 0.02, rel_err(v_pt, ref_v) <= 0.02,
        rel_err(ratio, ref_ratio) <= 0.02, linf_u <= 0.02, linf_v <= 0.02,
    ]) else "FAIL",
}

out = _HERE / "independent_results.json"
out.write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
print(f"[independent_check] wrote {out}")
