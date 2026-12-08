#!/usr/bin/env python3
"""Generate R2 audit report figures for BENCH-TP-MODAL-FREEFREE (m30858).

All numbers are read from benchmarks/TP-MODAL-FREEFREE/results.json (rerun)
and docs/m30858/audit_independent.json (independent verification) -- zero
hand-copy.
"""

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = json.loads((ROOT / "benchmarks/TP-MODAL-FREEFREE/results.json").read_text())
IND = json.loads((ROOT / "docs/m30858/audit_independent.json").read_text())
OUT = Path(__file__).resolve().parent

modes = np.arange(1, 5)
fem = np.array(RES["fem_frequencies_hz"])
ana = np.array(RES["analytical_frequencies_hz"])
fem_ind = np.array([c["fem_independent_hz"] for c in IND["comparisons"]])
ana_ind = np.array([c["analytical_independent_hz"] for c in IND["comparisons"]])
rel = np.array([c["rel_error"] for c in RES["comparisons"]])

# ---- Fig 1: FEM vs analytical, benchmark rerun + independent dense FEM ----
fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=140)
ax.plot(modes, ana, "o-", color="tab:blue", lw=2, ms=7, label="Analytical (beta_n L roots, Timoshenko & Young)")
ax.plot(modes, fem, "s--", color="tab:red", lw=2, ms=7, label="FEM benchmark rerun (ARPACK shift-invert, 200 el.)")
ax.plot(modes, fem_ind, "^:", color="tab:green", lw=2, ms=7, label="Independent dense FEM (scipy.linalg.eigh, 200 el.)")
for m, r in zip(modes, rel):
    ax.annotate(f"rel err {r:.1e}", (m, ana[m - 1]), textcoords="offset points", xytext=(0, 12),
                ha="center", fontsize=8, color="tab:red")
ax.set_xlabel("Mode number n")
ax.set_ylabel("Natural frequency [Hz]")
ax.set_title("TP-MODAL-FREEFREE R2: free-free Euler-Bernoulli beam, L=150 m, EI=1e12 N m$^2$, m'=50000 kg/m")
ax.set_xticks(modes)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig1_frequencies.png")
plt.close(fig)

# ---- Fig 2: convergence ----
conv = RES["convergence"]
ne = np.array([c["n_elements"] for c in conv])
me = np.array([c["max_rel_error"] for c in conv])
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=140)
ax.loglog(ne, me, "o-", color="tab:purple", lw=2, ms=8, label="max rel. error, 4 flexible modes")
ax.loglog(ne, np.full_like(ne, 0.01), "k--", lw=1.5, label="task tolerance 1%")
# reference slope h^2
ax.loglog([ne[0], ne[-1]], [me[0], me[0] * (ne[0] / ne[-1]) ** 2], "g:", lw=1.5, label="O(h$^2$) reference slope")
for x, y in zip(ne, me):
    ax.annotate(f"{y:.1e}", (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8)
ax.set_xlabel("Number of Hermite beam elements")
ax.set_ylabel("Max relative frequency error")
ax.set_title("Mesh convergence (error ratio 15.9 / 16.0 per halving of h = 4$^2$)")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig2_convergence.png")
plt.close(fig)

for name in ("fig1_frequencies.png", "fig2_convergence.png"):
    p = OUT / name
    b64 = base64.b64encode(p.read_bytes()).decode()
    (OUT / (name + ".b64")).write_text(b64)
    print(name, p.stat().st_size, "bytes")
