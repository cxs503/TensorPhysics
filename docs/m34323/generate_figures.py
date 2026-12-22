"""Generate figures for m34323 FEM→DEM handoff verification report."""
import json
import os
import sys
import base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "src")

# Load results
with open("artifacts/m34323/results.json") as f:
    results = json.load(f)

os.makedirs("artifacts/m34323", exist_ok=True)

# Create figure: conservation residuals vs case
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

cases = [f"L={r['length_m']}m, {r['rate_kind']}" for r in results]
mass_res = [r["mass_residual"] for r in results]
mom_res = [r["momentum_residual"] for r in results]
energy_res = [r["energy_residual"] for r in results]

x = np.arange(len(cases))
width = 0.25

axes[0].bar(x - width, mass_res, width, label="Mass residual", color="#2196F3")
axes[0].axhline(0.01, color="red", linestyle="--", label="Threshold 1%")
axes[0].set_ylabel("Relative error")
axes[0].set_title("Mass Conservation")
axes[0].set_xticks(x)
axes[0].set_xticklabels(cases, rotation=45, ha="right", fontsize=8)
axes[0].legend(fontsize=8)
axes[0].set_yscale("log")

axes[1].bar(x, mom_res, width, label="Momentum residual", color="#4CAF50")
axes[1].axhline(0.02, color="red", linestyle="--", label="Threshold 2%")
axes[1].set_ylabel("Relative error")
axes[1].set_title("Momentum Conservation")
axes[1].set_xticks(x)
axes[1].set_xticklabels(cases, rotation=45, ha="right", fontsize=8)
axes[1].legend(fontsize=8)
axes[1].set_yscale("log")

axes[2].bar(x + width, energy_res, width, label="Energy residual", color="#FF9800")
axes[2].axhline(0.05, color="red", linestyle="--", label="Threshold 5%")
axes[2].set_ylabel("Relative error")
axes[2].set_title("Energy Conservation")
axes[2].set_xticks(x)
axes[2].set_xticklabels(cases, rotation=45, ha="right", fontsize=8)
axes[2].legend(fontsize=8)
axes[2].set_yscale("log")

plt.tight_layout()
plt.savefig("artifacts/m34323/conservation_residuals.png", dpi=150, bbox_inches="tight")
plt.close()

# Create figure: energy release vs span
fig, ax = plt.subplots(figsize=(8, 5))
lengths = [r["length_m"] for r in results]
kinetic = [r["release_kinetic_j"] for r in results]
colors = ["#2196F3" if r["rate_kind"] == "quasi_static" else "#F44336" for r in results]
ax.scatter(lengths, kinetic, c=colors, s=100, zorder=3)
for i, r in enumerate(results):
    ax.annotate(f"{kinetic[i]:.1f} J", (lengths[i], kinetic[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
ax.set_xlabel("Beam span L (m)")
ax.set_ylabel("Released kinetic energy (J)")
ax.set_title("FEM→DEM Energy Release vs Span")
ax.legend(["Quasi-static", "Dynamic"])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("artifacts/m34323/energy_release_vs_span.png", dpi=150, bbox_inches="tight")
plt.close()

print("Figures generated successfully.")
