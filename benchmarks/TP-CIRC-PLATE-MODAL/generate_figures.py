#!/usr/bin/env python3
"""Figures for benchmark TP-CIRC-PLATE-MODAL (m35382).

fig1_convergence.png : lambda^2 (fundamental axisymmetric mode) vs number of
                       radial elements, log-log, with Leissa reference line
                       and an O(h^4) reference slope.
fig2_mode_shape.png  : FEM fundamental mode shape (n=40) vs the analytic
                       Bessel shape J0(l r) - J0(l)/I0(l) * I0(l r),
                       both normalized to unit amplitude.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import i0, i1, j0, j1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

REF_LAM2 = 10.215826229867284
LAM = 3.196220616582541  # brentq root of J0 I1 + I0 J1 = 0 (this mission)


def main() -> None:
    res = json.loads((HERE / "results.json").read_text())
    meshes = res["meshes"]
    n = [m["n_elem"] for m in meshes]
    lam2 = [m["lam2"][0] for m in meshes]

    # ---- fig 1: convergence ------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.loglog(n, lam2, "o-", color="tab:blue", lw=1.5, ms=6,
              label="FEM $\\lambda^2$ (consistent mass)")
    ax.loglog([min(n), max(n)], [REF_LAM2, REF_LAM2], "k--", lw=1.2,
              label=f"Leissa (1969) $\\lambda^2$ = {REF_LAM2:.4f}")
    n0 = n[0]
    ax.loglog([n0, n0 * 4], [lam2[0], lam2[0] / 4**4], "g:", lw=1.5,
              label="O(h$^4$) reference slope")
    for ni, li in zip(n, lam2):
        ax.annotate(f"n={ni}\n{li:.6f}", (ni, li),
                    textcoords="offset points", xytext=(8, -14), fontsize=8)
    ax.set_xlabel("radial elements n")
    ax.set_ylabel("$\\lambda^2 = \\omega a^2\\sqrt{\\rho h/D}$")
    ax.set_title("Clamped circular plate, fundamental axisymmetric mode\n"
                 "FEM vs Leissa (1969) Table 2.1")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "fig1_convergence.png", dpi=150)
    plt.close(fig)

    # ---- fig 2: mode shape -------------------------------------------------
    m40 = meshes[-1]
    r = np.array(m40["r"])
    w_fe = np.array(m40["mode1_w"])
    w_fe = w_fe / np.max(np.abs(w_fe))

    r_fine = np.linspace(0.0, 1.0, 400)
    w_an = j0(LAM * r_fine) - j0(LAM) / i0(LAM) * i0(LAM * r_fine)
    w_an = w_an / np.max(np.abs(w_an))

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(r_fine, w_an, "k-", lw=1.5,
            label="analytic $J_0(\\lambda r)-\\frac{J_0(\\lambda)}{I_0(\\lambda)}I_0(\\lambda r)$")
    ax.plot(r, w_fe, "o-", color="tab:blue", lw=1.2, ms=4,
            label=f"FEM n={m40['n_elem']} (consistent mass)")
    ax.set_xlabel("r / a")
    ax.set_ylabel("w (normalized)")
    ax.set_title("Fundamental axisymmetric mode shape, clamped circular plate")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig2_mode_shape.png", dpi=150)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
