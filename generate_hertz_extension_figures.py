#!/usr/bin/env python3
"""Generate the TP-SNEDDON-PUNCH T2 (Hertz extension) report figures.

Figure 1: force-displacement curve -- analytic Hertz P(delta) vs the FEM
          cross-check points (prescribed-displacement quarter-block).
Figure 2: convergence curve -- FEM force relative error vs mesh size (log-log)
          with the observed order.

Reads the T2 artifact ``benchmarks/TP-SNEDDON-PUNCH/hertz_extension.json``
(zero hand-copied numbers) and writes PNGs to ``artifacts/TP-SNEDDON-PUNCH/``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_indentation.analytics import hertz_force, reduced_modulus

BENCH = _ROOT / "benchmarks" / "TP-SNEDDON-PUNCH"
ART = _ROOT / "artifacts" / "TP-SNEDDON-PUNCH"


def main() -> None:
    with open(BENCH / "hertz_extension.json", "r", encoding="utf-8") as fh:
        result = json.load(fh)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = result["params"]
    E, nu, R = p["E_Pa"], p["nu"], p["R_m"]
    E_star = reduced_modulus(E, nu)
    delta_max = p["delta_m"]
    meshes = result["meshes"]

    # ---- Figure 1: force-displacement --------------------------------------
    d_grid = np.linspace(0.0, delta_max * 1.05, 200)
    p_hertz = np.asarray([hertz_force(E_star, R, d) for d in d_grid])
    # FEM points: the meshes table has the force at the single benchmark delta;
    # the force-displacement curve is the Hertz closed form (the FEM point is
    # the T2 benchmark value at delta_max).
    fem_d = [delta_max] * len(meshes)
    fem_f = [m["force_N"] for m in meshes]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.plot(d_grid * 1e6, p_hertz, "-", color="tab:red", lw=2.2,
            label=r"Hertz $P=\frac{4}{3}E^*\sqrt{R}\,\delta^{3/2}$")
    for m, d, f in zip(meshes, fem_d, fem_f):
        ax.plot(d * 1e6, f, "o", color="tab:blue", ms=7,
                label=f"FEM {tuple(m['dims'])}")
    ax.plot(delta_max * 1e6, hertz_force(E_star, R, delta_max),
            "s", color="k", ms=8, zorder=6,
            label=f"benchmark $\\delta$={delta_max*1e6:.0f}$\\mu$m")
    ax.set_xlabel(r"penetration $\delta$ [$\mu$m]")
    ax.set_ylabel("indentation force $P$ [N]")
    ax.set_title("TP-SNEDDON-PUNCH T2: Hertz force vs FEM cross-check")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- Figure 2: convergence ----------------------------------------------
    ax = axes[1]
    h = np.array([m["h_global_m"] for m in meshes])
    err = np.array([m["relative_error"] for m in meshes])
    ax.loglog(h, err, "o-", color="tab:blue", ms=7, lw=1.8)
    order = result["convergence"]["observed_order"]
    if order is not None:
        # reference line with the observed slope through the first point
        h_ref = np.array([h[0], h[-1]])
        err_ref = err[0] * (h_ref / h[0]) ** order
        ax.loglog(h_ref, err_ref, "--", color="tab:red", lw=1.5,
                  label=f"slope {order:.2f} (gate $\\geq$1.5)")
    ax.axhline(0.05, color="k", ls=":", lw=1.2, label="5% gate")
    ax.set_xlabel(r"mesh size $h = L/n$ [m]")
    ax.set_ylabel("relative force error $|P_{FEM}-P_{Hertz}|/P_{Hertz}$")
    ax.set_title("TP-SNEDDON-PUNCH T2: convergence of the FEM force")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    ART.mkdir(parents=True, exist_ok=True)
    out = ART / "hertz_extension_curve.png"
    fig.savefig(out, dpi=150)
    print(f"figure written to {out}")


if __name__ == "__main__":
    main()
