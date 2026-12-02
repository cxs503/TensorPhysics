#!/usr/bin/env python
"""Generate report figures for TP-ADFREEZE-SALINE from results.json (zero hand-copy)."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorphysics.ice.adfreeze import (  # noqa: E402
    adfreeze_strength_state,
    brine_volume_fraction,
)

res = json.loads((_HERE / "results.json").read_text())
p = res["detail"]["inputs"]
T0, S0, t0, ra0 = p["T_C"], p["salinity_gkg"], p["contact_time_s"], p["roughness_um"]
ref = res["ref"]

# --- Fig 1: ratio vs temperature, reference band -------------------------
temps = np.linspace(-2.0, -20.0, 81)
ratios = []
for t in temps:
    s = adfreeze_strength_state(t, t0, S0, ra0)
    f = adfreeze_strength_state(t, t0, 0.0, ra0)
    ratios.append(s.tau_adfreeze_mpa / f.tau_adfreeze_mpa)
ratios = np.array(ratios)

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
ax.plot(temps, ratios, "b-", lw=2, label="TensorPhysics model ratio")
ax.axhspan(ref["value"] - 0.10, ref["value"] + 0.10, color="orange", alpha=0.35,
           label=f"Jordaan (2001) datum {ref['value']:.2f} +- 0.10")
ax.axhline(ref["value"], color="orange", ls="--", lw=1)
ax.plot([T0], [res["got"]["saline_to_fresh_strength_ratio"]], "ro", ms=9,
        label=f"case point T={T0:.0f} degC: {res['got']['saline_to_fresh_strength_ratio']:.3f}")
ax.set_xlabel("ice temperature [degC]")
ax.set_ylabel("saline / freshwater adfreeze strength ratio [-]")
ax.set_title("TP-ADFREEZE-SALINE: salinity penalty vs temperature (S=32 g/kg, t=1e5 s)")
ax.invert_xaxis()
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(_HERE / "fig_ratio_vs_temp.png")
plt.close(fig)

# --- Fig 2: factor decomposition at the case point ------------------------
sal = res["detail"]["saline"]
fre = res["detail"]["freshwater"]
factors = {
    "tau_ref ratio\n(liquidus dT shift)": sal["tau_reference_MPa"] / fre["tau_reference_MPa"],
    "eta ratio\n(frozen area)": sal["frozen_area_fraction"] / fre["frozen_area_fraction"],
    "phi_salt\n(brine penalty)": sal["salinity_factor"],
}
fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
vals = list(factors.values())
bars = ax.bar(list(factors.keys()), vals, color=["#4878a8", "#6aa84f", "#d65f5f"], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_ylabel("factor [-]")
ax.set_title(f"Factor decomposition of ratio {res['got']['saline_to_fresh_strength_ratio']:.3f} "
             f"at T={T0:.0f} degC, S={S0:.0f} g/kg")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(_HERE / "fig_factor_decomposition.png")
plt.close(fig)

# --- sensitivity numbers for the report (written to json, zero hand-copy) -
sens = {
    "brine_volume_fraction": brine_volume_fraction(T0, S0),
    "seawater_freezing_point_C": sal["freezing_point_C"],
    "undercooling_saline_K": sal["undercooling_K"],
    "undercooling_fresh_K": fre["undercooling_K"],
    "tau_ref_ratio": sal["tau_reference_MPa"] / fre["tau_reference_MPa"],
    "phi_salt": sal["salinity_factor"],
    "eta_ratio": sal["frozen_area_fraction"] / fre["frozen_area_fraction"],
    "ratio_vs_temp": {"temps_C": temps.tolist(), "ratios": ratios.tolist()},
}
(_HERE / "sensitivity.json").write_text(json.dumps(sens, indent=2) + "\n")
print("figures + sensitivity.json written")
