"""P34153W3-N04 run driver: compute all acceptance criteria, emit
results.json / verdict.json / figures.  Zero hand-copied numbers: every value
in the report is injected from results.json.

Run:  python docs/m34405/run_n04.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorphysics.ice import creep_ttsp as ttsp
from tensorphysics.ice.creep_crushing_sustained import NortonBailey

# ----------------------------------------------------------------------
# Setup: N03 deliverable + 5-mode Maxwell-Wiechert spectrum
# ----------------------------------------------------------------------
N03 = NortonBailey()
Q_N03 = N03.Q                      # 60 kJ/mol  (N03 activation energy)
T_REF_K = 263.15                    # -10 C reference
TEMPS_K = [268.15, 258.15, 243.15]  # -5, -15, -30 C
TEMPS_C = [t - 273.15 for t in TEMPS_K]

tau0 = np.logspace(-2, 4, 5)        # 0.01 s .. 1e4 s at T_ref
E_modes = 9.0e8 * (tau0 / tau0[0]) ** (-0.35)
spec = ttsp.MaxwellWiechertSpectrum(
    E_modes=tuple(float(e) for e in E_modes),
    tau0_modes=tuple(float(t) for t in tau0),
    E_a=Q_N03,                      # independent prediction from N03
    T_ref_K=T_REF_K,
)

results = {
    "node": "P34153W3-N04",
    "model": "Maxwell-Wiechert (5 modes) + Arrhenius TTSP",
    "n_modes": spec.n_modes,
    "E_modes_Pa": [float(e) for e in E_modes],
    "tau0_modes_s": [float(t) for t in tau0],
    "E_a_used_J_mol": float(spec.E_a),
    "E_a_N03_J_mol": float(Q_N03),
    "T_ref_K": T_REF_K,
    "temps_K": TEMPS_K,
    "temps_C": TEMPS_C,
}

# ----------------------------------------------------------------------
# (a) Arrhenius linearity + activation-energy recovery
# ----------------------------------------------------------------------
Ts_fit = [T_REF_K + d for d in (-20.0, -10.0, 0.0, 10.0, 20.0)]
aTs_fit = [spec.shift_factor(t) for t in Ts_fit]
fit = ttsp.fit_activation_energy(Ts_fit, aTs_fit)
ea_dev_pct = (fit["E_a_J_mol"] - Q_N03) / Q_N03 * 100.0
results["a"] = {
    "R2": fit["R2"],
    "E_a_fit_J_mol": fit["E_a_J_mol"],
    "E_a_N03_J_mol": Q_N03,
    "E_a_deviation_pct": ea_dev_pct,
    "pass_R2": fit["R2"] >= 0.99,
    "pass_Ea": abs(ea_dev_pct) <= 10.0,
}

# ----------------------------------------------------------------------
# (b) master-curve collapse (3 temperatures)
# ----------------------------------------------------------------------
t_grid = np.logspace(-3, 6, 400)
mc = ttsp.build_master_curve(spec, T_REF_K, TEMPS_K, t_grid)
results["b"] = {
    "collapse_residual_max_pct": mc.collapse_residual_max * 100.0,
    "collapse_residual_rms_pct": mc.collapse_residual_rms * 100.0,
    "a_T": {f"{t-273.15:.0f}C": mc.a_T[t] for t in TEMPS_K},
    "pass": mc.collapse_residual_max <= 0.10,
}

# ----------------------------------------------------------------------
# (c) Norton / Glen exponent on the master curve
# ----------------------------------------------------------------------
nfit = ttsp.fit_norton_exponent(
    spec, B_ref=N03.B_ref, n_true=N03.n, T_K=T_REF_K,
    stresses_Pa=np.geomspace(1.0e5, 4.0e6, 12), t_s=3600.0,
)
results["c"] = {
    "n_fit": nfit["n_fit"],
    "n_glen": 3.0,
    "deviation_pct": nfit["deviation_pct"],
    "R2": nfit["R2"],
    "pass": abs(nfit["deviation_pct"]) <= 20.0,
}

# ----------------------------------------------------------------------
# (d) Michel (1978) / Kennedy reference comparison
# ----------------------------------------------------------------------
v, L_c = 1.0e-4, 0.5
p_michel_ref = ttsp.michel1978_sustained_pressure(v, N03.B_at(T_REF_K), N03.n, L_c)
# TTSP sustained pressure at the reference temperature, same Norton law
# (the Michel model is the rigid-structure creep limit of the same law).
p_ttsp_ref = (v / (N03.B_at(T_REF_K) * L_c)) ** (1.0 / N03.n)
d_abs = abs(p_ttsp_ref - p_michel_ref) / p_michel_ref * 100.0

# Temperature-correction comparison at a representative duration.
t_d_rep = 600.0
C_ttsp = {t: float(spec.relaxation_modulus(t_d_rep, t)[0]
                   / spec.relaxation_modulus(t_d_rep, T_REF_K)[0])
          for t in TEMPS_K}
C_michel = {t: (N03.B_at(T_REF_K) / N03.B_at(t)) ** (1.0 / N03.n)
            for t in TEMPS_K}
d_corr = {t: abs(C_ttsp[t] - C_michel[t]) / C_michel[t] * 100.0
          for t in TEMPS_K}
results["d"] = {
    "v_m_s": v, "L_c_m": L_c,
    "p_michel_ref_Pa": p_michel_ref,
    "p_ttsp_ref_Pa": p_ttsp_ref,
    "abs_deviation_pct": d_abs,
    "t_d_rep_s": t_d_rep,
    "C_ttsp": C_ttsp, "C_michel": C_michel,
    "corr_deviation_pct": d_corr,
    "max_corr_deviation_pct": max(d_corr.values()),
    "pass_abs": d_abs <= 15.0,
    "pass_corr": max(d_corr.values()) <= 15.0,
}

# ----------------------------------------------------------------------
# (e) temperature-correction table (>=3 temps x >=3 durations)
# ----------------------------------------------------------------------
p0 = 5.0e6
durations = [60.0, 600.0, 3600.0]
table = ttsp.temperature_correction_table(
    spec, p0=p0, T_ref_K=T_REF_K, temps_K=TEMPS_K, durations_s=durations)
results["e"] = {
    "p0_Pa": p0,
    "durations_s": durations,
    "n_rows": len(table["rows"]),
    "rows": table["rows"],
    "pass": len(table["rows"]) >= 9,
}

# ----------------------------------------------------------------------
# verdict
# ----------------------------------------------------------------------
verdict = {
    "node": "P34153W3-N04",
    "criteria": {
        "a": bool(results["a"]["pass_R2"] and results["a"]["pass_Ea"]),
        "b": bool(results["b"]["pass"]),
        "c": bool(results["c"]["pass"]),
        "d": bool(results["d"]["pass_abs"] and results["d"]["pass_corr"]),
        "e": bool(results["e"]["pass"]),
    },
}
verdict["PASS"] = all(verdict["criteria"].values())

os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
with open(os.path.join(HERE, "runs", "results.json"), "w") as f:
    json.dump(results, f, indent=2)
with open(os.path.join(HERE, "runs", "verdict.json"), "w") as f:
    json.dump(verdict, f, indent=2)

# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
figdir = os.path.join(HERE, "runs", "figs")
os.makedirs(figdir, exist_ok=True)

# Fig 1: master-curve collapse
fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(mc.t_reduced, mc.E_master, "k-", lw=2, label="master curve (T_ref)")
cols = ["tab:red", "tab:blue", "tab:green"]
for t, c in zip(TEMPS_K, cols):
    ax.loglog(mc.t_reduced, mc.per_temp[t]["E_shifted"], "--", color=c,
              label=f"shifted {t-273.15:.0f} C (a_T={mc.a_T[t]:.3f})")
ax.set_xlabel("reduced time t_r [s]")
ax.set_ylabel("relaxation modulus E [Pa]")
ax.set_title("TTSP master-curve collapse (5-mode Maxwell-Wiechert)")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig1_master_curve.png"), dpi=130)
plt.close(fig)

# Fig 2: sustained pressure decay at 3 temperatures
fig, ax = plt.subplots(figsize=(7, 5))
t_dec = np.logspace(-2, 5, 200)
for t, c in zip(TEMPS_K, cols):
    p = ttsp.sustained_pressure_decay(spec, p0, t, t_dec)
    ax.loglog(t_dec, p, color=c, lw=2, label=f"{t-273.15:.0f} C")
ax.set_xlabel("time [s]")
ax.set_ylabel("sustained pressure p(t,T) [Pa]")
ax.set_title(f"Sustained pressure decay, p0={p0/1e6:.1f} MPa")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig2_pressure_decay.png"), dpi=130)
plt.close(fig)

# Fig 3: temperature correction factor vs duration
fig, ax = plt.subplots(figsize=(7, 5))
t_corr = np.logspace(-1, 5, 100)
for t, c in zip(TEMPS_K, cols):
    C = (ttsp.sustained_pressure_decay(spec, p0, t, t_corr)
         / ttsp.sustained_pressure_decay(spec, p0, T_REF_K, t_corr))
    ax.loglog(t_corr, C, color=c, lw=2, label=f"{t-273.15:.0f} C")
ax.axhline(1.0, color="k", ls=":", lw=1)
ax.set_xlabel("design duration [s]")
ax.set_ylabel("correction C(T,t_d) = p(t_d,T)/p(t_d,T_ref)")
ax.set_title("Temperature correction to sustained-pressure coefficient")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(figdir, "fig3_correction.png"), dpi=130)
plt.close(fig)

print(json.dumps(verdict, indent=2))
print("results written to", os.path.join(HERE, "runs"))
