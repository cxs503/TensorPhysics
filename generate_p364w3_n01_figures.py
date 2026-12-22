"""Generate the P364W3-N01 report figures (cohesive + mortar).

Produces:
* fig_dcb_enf_mmb.png -- DCB / ENF / MMB load-displacement curves;
* fig_bk_law.png      -- B-K mixed-mode toughness vs the mode mixity;
* fig_mortar_hertz.png -- mortar-contact indentation vs the Hertz curve.
"""
from __future__ import annotations

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")

from tensorphysics.cohesive_3d import (
    DCBBenchmark,
    ENFBenchmark,
    MMBBenchmark,
    run_cohesive_benchmarks,
    mmb_mode_mixity,
)
from tensorphysics.cohesive_3d.benchmark import _lever_arm_for_mixity
from tensorphysics.mortar_contact import (
    CylindricalIndenter,
    PlaneStrainMesh,
    hertz_indentation,
    simulate_indentation,
)

OUT = "artifacts/p364w3_n01"


def main() -> None:
    import os
    os.makedirs(OUT, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. DCB / ENF / MMB load-displacement curves
    # ------------------------------------------------------------------ #
    dcb = DCBBenchmark().run()
    c_mid = _lever_arm_for_mixity(0.5, 0.1)
    enf = ENFBenchmark().run()
    mmb = MMBBenchmark(E=135e9, G_Ic=280.0, G_IIc=790.0, eta=1.75,
                       c=c_mid, L=0.1, a_0=0.05, B=0.025, h=0.003).run()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(dcb.result.displacements * 1e3, dcb.result.loads,
            label=f"DCB (mode I)  $P_c$={dcb.P_c_sim:.1f} N", lw=2)
    ax.plot(enf.result.displacements * 1e3, enf.result.loads,
            label=f"ENF (mode II)  $P_c$={enf.P_c_sim:.1f} N", lw=2)
    ax.plot(mmb.result.displacements * 1e3, mmb.result.loads,
            label=f"MMB ($\\psi$={mmb.mode_mixity():.2f})  $P_c$={mmb.P_c_sim:.1f} N", lw=2)
    ax.set_xlabel("load-point displacement [mm]")
    ax.set_ylabel("load [N]")
    ax.set_title("DCB / ENF / MMB delamination benchmarks (CFRP-like)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_dcb_enf_mmb.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # 2. B-K mixed-mode toughness
    # ------------------------------------------------------------------ #
    rep = run_cohesive_benchmarks()
    psi_vals = np.linspace(0, 1, 100)
    G_c = 280.0 + (790.0 - 280.0) * psi_vals ** 1.75

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(psi_vals, G_c, label="B-K law $G_c(\\psi)$", lw=2, color="tab:blue")
    for s in rep.bk_sweep:
        ax.plot(s["psi"], s["G_c_computed"], "o", ms=8,
                label=f"$G_I/G_T$={s['G_I_over_G_T']:.1f} (err {s['rel_error']*100:.2f}%)")
    ax.set_xlabel("mode mixity $\\psi = G_{II}/G_T$")
    ax.set_ylabel("fracture toughness $G_c$ [J/m$^2$]")
    ax.set_title("Benzeggagh-Kenane mixed-mode criterion")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_bk_law.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # 3. Mortar-contact indentation vs Hertz
    # ------------------------------------------------------------------ #
    mesh = PlaneStrainMesh(30, 8, 4.0, 0.5, 5e9, 0.3)
    ind = CylindricalIndenter(0.1, 2.0, 0.5 + 0.1)
    deltas = np.geomspace(1e-6, 5e-3, 12)
    res = simulate_indentation(mesh, ind, 1e6, deltas)

    P_hertz = np.linspace(1e2, 2e6, 200)
    d_hertz = hertz_indentation(P_hertz, 0.1, 5e9, 0.3)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(res.loads, res.displacements * 1e3, "o-", lw=2,
            label="mortar FEM (ice plate on Winkler)")
    ax.plot(P_hertz, d_hertz * 1e3, "--", lw=2,
            label="Hertz $\\delta=(P\\sqrt{R}/E^*)^{2/3}$")
    ax.set_xlabel("contact load $P$ [N/m]")
    ax.set_ylabel("indentation $\\delta$ [mm]")
    ax.set_title("Ice-structure indentation: mortar contact vs Hertz")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_mortar_hertz.png", dpi=150)
    plt.close(fig)

    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
