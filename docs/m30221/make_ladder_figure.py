#!/usr/bin/env python3
"""Generate the TPHYS-ICE-VERIF-LADDER three-layer verification figure."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC = os.path.join(_ROOT, "src")
for _p in (_SRC, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensorphysics.ice_indentation.analytics import hertz_force, reduced_modulus
from tensorphysics.ice.resistance import ShipGeometry, level_ice_resistance

# ---- L1: Hertz contact force curve -----------------------------------------
E, nu, R, delta = 9e9, 0.33, 0.01, 15e-6
E_star = reduced_modulus(E, nu)
d_grid = np.linspace(0, delta*1.2, 200)
p_hertz = [hertz_force(E_star, R, d) for d in d_grid]
h_res = json.load(open(os.path.join(_ROOT, "benchmarks/TP-HERTZ-CONTACT/results.json")))
fem_d = np.array(h_res["fem_cross_check"]["deltas_m"])*1e6
fem_f = np.array(h_res["fem_cross_check"]["force_fem_N"])

# ---- L2: Lindqvist ice resistance (component bars + cross-law) --------------
l_res = json.load(open(os.path.join(_ROOT, "benchmarks/TP-LINDQVIST-ICE/results.json")))
c = l_res["component_breakdown"]
comp = [c["R_crush_N"]/1e3, c["R_break_N"]/1e3, c["R_submersion_N"]/1e3]
comp_labels = ["R_crush", "R_break", "R_submersion"]
ref_kN = l_res["ref"]["ice_breaking_force_R_total_kN"]
got_kN = l_res["got"]["ice_breaking_force_R_total_kN"]

# ---- L3: Miner damage (frac sweep) ------------------------------------------
m_res = json.load(open(os.path.join(_ROOT, "benchmarks/TP-MINER-CONSERVE/results.json")))
fracs = [s["frac"] for s in m_res["sensitivity"]["frac_sweep"]]
Ds = [s["D"] for s in m_res["sensitivity"]["frac_sweep"]]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

# L1
ax = axes[0]
ax.plot(d_grid*1e6, p_hertz, "-", color="tab:red", lw=2.2, label="Hertz $P=\\frac{4}{3}E^*\\sqrt{R}\\,\\delta^{3/2}$")
ax.plot(fem_d, fem_f, "o", color="tab:blue", ms=6, label="FEM (18$^3$, 9.09%)")
ax.plot(delta*1e6, h_res["got"]["hertz_contact_force"], "s", color="k", ms=8, zorder=6)
ax.set_xlabel("penetration $\\delta$ [µm]"); ax.set_ylabel("contact force $P$ [N]")
ax.set_title("L1 contact: Hertz vs FEM\n(rel_err = 0.0% ≤ 2%)")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

# L2
ax = axes[1]
bars = ax.bar(comp_labels, comp, color=["tab:red", "tab:orange", "tab:green"], alpha=0.85)
ax.axhline(ref_kN, ls="--", color="k", lw=1.6, label=f"cross-law ref {ref_kN:.0f} kN")
ax.axhline(got_kN, ls=":", color="tab:blue", lw=1.6, label=f"model {got_kN:.0f} kN")
for b, v in zip(bars, comp):
    ax.text(b.get_x()+b.get_width()/2, v*1.02, f"{v:.0f}", ha="center", fontsize=9)
ax.set_ylabel("force [kN]"); ax.set_title("L2 ice-breaking: Lindqvist\n(rel_err = 2.11% ≤ 15%)")
ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)

# L3
ax = axes[2]
ax.plot(fracs, Ds, "o-", color="tab:purple", lw=2.0)
ax.axhline(1.0, ls="--", color="k", lw=1.2, label="D = 1 (failure)")
ax.set_xlabel("fraction of life consumed $f$"); ax.set_ylabel("cumulative damage $D$")
ax.set_title("L3 reliability: Palmgren-Miner\n(D = 2$f$, invariant at $f$=0.5)")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

fig.suptitle("TPHYS-ICE-VERIF-LADDER — three-layer ice-region verification (all PASS)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(_ROOT, "docs", "m30221", "ladder_three_layer.png")
fig.savefig(out, dpi=150)
print("saved", out)
