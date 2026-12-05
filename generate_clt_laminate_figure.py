#!/usr/bin/env python3
"""Generate the TP-CLT-LAMINATE report figure: A11 vs thickness (linear CLT scaling)
and computed-vs-reference comparison. Numbers injected from results.json (zero hand-copy)."""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from tensorphysics.composite_mechanics.laminate_plate import (
    Lamina, T300_5208, abd_matrices,
)

RESULTS = json.loads((REPO_ROOT / "artifacts" / "TP-CLT-LAMINATE" / "results.json").read_text())
lam = T300_5208()
A11_ref = RESULTS["reference"]["A11_N_m"] / 1e6  # MN/m

# --- Panel 1: A11 vs laminate thickness (2..16 plies, linear CLT scaling) ---
hs = []
A11s = []
for n in range(2, 17, 2):
    t = 0.000125
    plies = []
    for i in range(n):
        plies.append((0.0 if i % 2 == 0 else 90.0, t))
    # make symmetric [0/90]...s
    half = plies[: n // 2]
    plies = half + list(reversed(half))
    A = float(abd_matrices(plies, lam)["A"][0, 0]) / 1e6
    hs.append(n * t * 1e3)  # mm
    A11s.append(A)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

ax1.plot(hs, A11s, "o-", color="#1f77b4", lw=2, label="CLT integral A11")
ax1.axhline(A11_ref, color="#d62728", ls="--", lw=1.5,
            label=f"ref (Reddy 2004) = {A11_ref:.4f} MN/m")
ax1.set_xlabel("laminate thickness h [mm]")
ax1.set_ylabel("A11 [MN/m]")
ax1.set_title("A11 ~ h (linear CLT scaling, [0/90]...s)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

# --- Panel 2: computed vs reference (machine precision) ---
got = RESULTS["results"]["A11_MN_m"]
rel = RESULTS["results"]["rel_error_A11"]
ax2.bar(["computed\n(CLT integral)", "reference\n(Reddy 2004)"],
        [got, A11_ref], color=["#1f77b4", "#d62728"], width=0.55)
ax2.set_ylabel("A11 [MN/m]")
ax2.set_title(f"rel_error = {rel:.2e} (≪ 2% tol)")
for i, v in enumerate([got, A11_ref]):
    ax2.text(i, v * 1.002, f"{v:.6f}", ha="center", fontsize=9)
ax2.set_ylim(0, A11_ref * 1.06)
ax2.grid(alpha=0.3, axis="y")

fig.tight_layout()
out = REPO_ROOT / "artifacts" / "TP-CLT-LAMINATE" / "clt_laminate.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print("figure written:", out)
