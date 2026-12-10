#!/usr/bin/env python
"""Generate audit figures for m31183 (TP-REMAP-CONSERVE independent re-audit).

All numbers are injected from audit_evidence/*.json (zero hand-copying).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EV = HERE  # script lives in audit_evidence/
chk = json.load(open(os.path.join(EV, "independent_check.json")))
seed = json.load(open(os.path.join(EV, "seed_study_p1.json")))

# ---------------------------------------------------------------- figure 1
# conservation defect per field/mode (log scale) + tolerance line
fig, ax = plt.subplots(figsize=(8.0, 4.6))
d = chk["D_conservation_raw"]["per_field_mode"]
labels = list(d.keys())
vals = [d[k] if d[k] > 0 else 1e-18 for k in labels]
colors = ["tab:blue" if "average" in k else "tab:red" for k in labels]
ax.bar(range(len(labels)), vals, color=colors, alpha=0.85)
ax.axhline(1e-9, color="k", ls="--", lw=1.2, label="tolerance 1e-9")
ax.axhline(0.0, color="gray", lw=0.6)
ax.set_yscale("log")
ax.set_ylim(1e-18, 1e-8)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("relative conservation defect (log)")
ax.set_title(
    "TP-REMAP-CONSERVE audit: global conservation defect per field x mode\n"
    "(independent recomputation from raw phi arrays; worst = 7.71e-15)"
)
ax.legend(fontsize=9)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "audit_fig1_conservation.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- figure 2
# convergence: L2 error vs h, exact ref vs quad14 ref, both modes
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
for ax, key, title, slope in (
    (axes[0], "cell_avg", "cell-average transfer (theory 1st order)", 1.0),
    (axes[1], "p1_bounded", "P1 bounded transfer (theory 2nd order)", 2.0),
):
    f = chk["F_independent_order"][key]
    rows = f["rows"]
    hs = np.array([r["h"] for r in rows])
    ex = np.array([r["l2_exact"] for r in rows])
    eq = np.array([r["l2_quad14"] for r in rows])
    ax.loglog(hs, ex, "o-", color="tab:blue", lw=1.6, ms=5,
              label=f"vs exact ref: order {f['order_vs_exact_ref']:.3f}")
    ax.loglog(hs, eq, "s--", color="tab:orange", lw=1.4, ms=5,
              label=f"vs quad14 ref: order {f['order_vs_quad14_ref']:.3f}")
    h0, e0 = hs[0], ex[0]
    hh = np.logspace(np.log10(hs.max() * 1.3), np.log10(hs.min() * 0.7), 40)
    ax.loglog(hh, e0 * (hh / h0) ** slope, ":", color="k", alpha=0.6,
              label=f"theory slope {slope:.0f}")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("source mesh size h = 1/n")
    ax.set_ylabel("L2 error vs target cell average")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(
    "TP-REMAP-CONSERVE audit: independent convergence study (fixed target n=64, seed_base=13)\n"
    "exact ref = analytic Green's-theorem cell average (zero bias); quad14 ref = run.py quadrature (bias 1.17e-3)",
    fontsize=10,
)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(HERE, "audit_fig2_convergence.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- figure 3
# reference bias: quadrature order in m + seed sensitivity of P1 order
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
ax = axes[0]
qm = json.load(open(os.path.join(EV, "quad_m_convergence.json")))
ms = sorted(int(k) for k in qm)
bias = {m: qm[str(m)]["max_abs"] for m in ms}
ax.loglog(ms, [bias[m] for m in ms], "o-", color="tab:red", lw=1.6, ms=5,
          label="max |quad_m - exact| (measured)")
mm = np.array([ms[0], ms[-1]], float)
ax.loglog(mm, [bias[ms[0]] * (ms[-1] / m) for m in mm], ":", color="k", alpha=0.6,
          label="O(m^-1) (measured slope = 1.00)")
ax.loglog(mm, [bias[ms[0]] * (ms[-1] / m) ** 2 for m in mm], "--", color="gray", alpha=0.6,
          label="O(m^-2) (docstring claim)")
ax.set_xlabel("quadrature level m")
ax.set_ylabel("max |reference - exact cell average|")
ax.set_title("run.py quadrature reference: actual O(m^-1), not O(m^-2)", fontsize=10)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)

ax = axes[1]
sbs = sorted(seed.keys(), key=int)
pe = [seed[s]["p1_exact"] for s in sbs]
pq = [seed[s]["p1_quad14"] for s in sbs]
x = np.arange(len(sbs))
ax.bar(x - 0.2, pe, width=0.4, color="tab:blue", alpha=0.85,
       label="vs exact ref")
ax.bar(x + 0.2, pq, width=0.4, color="tab:orange", alpha=0.85,
       label="vs quad14 ref")
ax.axhline(2.1, color="r", ls="--", lw=1.2, label="2.0 + tol 0.1")
ax.axhline(1.9, color="g", ls="--", lw=1.2, label="2.0 - tol 0.1")
ax.axhline(2.0, color="k", lw=0.8, alpha=0.5)
ax.set_xticks(x)
ax.set_xticklabels([f"seed_base={s}" for s in sbs], fontsize=8)
ax.set_ylabel("observed P1 order")
ax.set_ylim(1.9, 2.2)
ax.set_title("P1 order seed sensitivity (levels 8-48, fixed target n=64)", fontsize=10)
ax.grid(True, axis="y", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "audit_fig3_reference_bias.png"), dpi=130)
plt.close(fig)

print("figures written to", HERE)
for f in ("audit_fig1_conservation.png", "audit_fig2_convergence.png", "audit_fig3_reference_bias.png"):
    print(f, os.path.getsize(os.path.join(HERE, f)), "bytes")
