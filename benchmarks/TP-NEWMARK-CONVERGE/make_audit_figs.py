#!/usr/bin/env python3
"""Independent re-verifier figures for TP-NEWMARK-CONVERGE (m30889).
Regenerated from a fresh re-run of the verdict.json repro_cmd; no numbers hand-typed.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tensorphysics.ice_vibration.integrators import newmark_linear

# ---- parameters (identical to verdict.json repro_cmd) ----
m, k, c, F0, f, T = 1.0, 157.9136704174077, 0.0, 1.0, 1.0, 10.0
dt_values = [0.1, 0.05, 0.025, 0.0125, 0.00625]
omega = 2 * math.pi * f
omega_n = math.sqrt(k / m)
r = omega / omega_n

def exact_response(t):
    return (F0 / k) / (1.0 - r**2) * (np.sin(omega * t) - r * np.sin(omega_n * t))

forcing = lambda t: F0 * math.sin(omega * t)

# ---- re-run all dt ----
rows = []
finest = None
for dt in dt_values:
    res = newmark_linear(mass=m, damping=c, stiffness=k, force=forcing,
                         duration_s=T, dt_s=dt)
    t_num = res.time_s
    x_num = res.displacement
    x_ex = exact_response(t_num)
    linf = float(np.max(np.abs(x_num - x_ex)))
    peak = float(np.max(np.abs(x_num)))
    rows.append(dict(dt=dt, linf=linf, peak=peak))
    if dt == min(dt_values):
        finest = (t_num, x_num)

# exact peak (fine grid)
t_g = np.linspace(0, T, 1000001)
peak_exact = float(np.max(np.abs(exact_response(t_g))))

dts = np.array([x["dt"] for x in rows])
linfs = np.array([x["linf"] for x in rows])
# asymptotic (last2) order
p_last2, _ = np.polyfit(np.log(dts[-2:]), np.log(linfs[-2:]), 1)

out = ROOT / "artifacts" / "TP-NEWMARK-CONVERGE"
out.mkdir(parents=True, exist_ok=True)

# ---- Figure 1: convergence ----
fig, ax = plt.subplots(figsize=(7, 5), dpi=95)
ax.loglog(dts, linfs, "o-", color="#1f77b4", lw=2, ms=7, label="Newmark-$\\beta$ (avg-accel) $L^\\infty$ error")
# O(dt^2) reference through the finest point
ref = linfs[-1] * (dts / dts[-1])**2
ax.loglog(dts, ref, "--", color="#d62728", lw=1.6, label="O($\\Delta t^2$) reference")
ax.set_xlabel("$\\Delta t$ (s)")
ax.set_ylabel("$\\max_t |x_{num}-x_{exact}|$ (m)")
ax.set_title(f"TP-NEWMARK-CONVERGE: asymptotic order = {p_last2:.3f} (theory 2.0)\n"
             f"m={m}, k={k:.6f}, r={r:.4f}, T={T}s")
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(out / "audit_convergence.png")
plt.close(fig)

# ---- Figure 2: time history (finest dt vs exact) ----
t_num, x_num = finest
t_f = np.linspace(0, T, 4000)
x_f = exact_response(t_f)
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=95)
ax.plot(t_f, x_f, "-", color="#2ca02c", lw=1.6, label="exact (analytical)")
ax.plot(t_num, x_num, ".", color="#1f77b4", ms=2.2, alpha=0.7,
        label=f"Newmark-$\\beta$, $\\Delta t$={min(dt_values)}")
ax.set_xlabel("t (s)")
ax.set_ylabel("x (m)")
ax.set_title(f"Finest-dt time history vs exact  (peak exact={peak_exact:.6e} m)")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(out / "audit_time_history.png")
plt.close(fig)

# ---- dump the numbers used (zero hand-copy source) ----
summary = dict(
    params=dict(m=m, k=k, c=c, F0=F0, f=f, T=T, omega_n=omega_n, omega=omega, r=r),
    peak_exact=peak_exact,
    per_dt=[dict(dt=x["dt"], linf=x["linf"], peak=x["peak"]) for x in rows],
    order_last2=float(p_last2),
    got_peak=rows[-1]["peak"],
    rel_err_peak=abs(rows[-1]["peak"] - peak_exact) / peak_exact,
    rel_err_order=abs(p_last2 - 2.0) / 2.0,
)
(out / "audit_numbers.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print("figures:", (out / "audit_convergence.png").exists(), (out / "audit_time_history.png").exists())
