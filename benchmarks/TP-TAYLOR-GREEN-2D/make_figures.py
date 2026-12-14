#!/usr/bin/env python3
"""Generate report figures for TP-TAYLOR-GREEN-2D from results.json.

All numbers are read from results.json (zero hand-copy). The final velocity
field for the contour panel is re-integrated with the same in-repo solver
(128x128, dt=0.01, ~30 s) so the figure is reproducible from this script alone.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorphysics.rom.fom_ns2d import NS2DSolver  # noqa: E402

R = json.loads((_HERE / "results.json").read_text())
P = R["params"]
NU, T = P["nu"], P["t_final"]
L = 2.0 * np.pi


def exact(x, y, t):
    d = math.exp(-2.0 * NU * t)
    return -np.sin(x) * np.cos(y) * d, np.cos(x) * np.sin(y) * d


def main() -> None:
    # ---- re-integrate primary case for the field panel -----------------
    nx = ny = 128
    s = NS2DSolver(nx=nx, ny=ny, Lx=L, Ly=L, nu=NU, forcing_amp=0.0,
                   dealias=True)
    x = np.linspace(0, L, nx, endpoint=False)
    y = np.linspace(0, L, ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    u0, v0 = exact(X, Y, 0.0)
    s.initialize(u0, v0)
    su, sv, times, energies = s.run_real(T, 0.01, save_interval=10)
    u_end, v_end = su[-1], sv[-1]
    u_ex, v_ex = exact(X, Y, T)

    # ---- fig 1: u field numerical vs exact + difference ----------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    vmax = 0.85
    im0 = ax[0].contourf(X, Y, u_end, levels=24, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax[0].set_title(f"u(x,y,t={T:g}) numerical (128$\\times$128)")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    im1 = ax[1].contourf(X, Y, u_ex, levels=24, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax[1].set_title("u exact  $-\\sin x\\cos y\\,e^{-2\\nu t}$")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    diff = u_end - u_ex
    im2 = ax[2].contourf(X, Y, diff, levels=24, cmap="RdBu_r",
                         vmin=-abs(diff).max(), vmax=abs(diff).max())
    ax[2].set_title(f"u num $-$ exact   (max $|\\Delta|$ = {abs(diff).max():.1e})")
    fig.colorbar(im2, ax=ax[2], fraction=0.046)
    for a in ax:
        a.set_xlabel("x"); a.set_ylabel("y")
    fig.suptitle("TP-TAYLOR-GREEN-2D  $\\nu$=0.01, t=10, periodic [0,2$\\pi$]$^2$", y=1.02)
    fig.tight_layout()
    fig.savefig(_HERE / "fig_u_field.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ---- fig 2: energy decay curve --------------------------------------
    prim = R["runs"]["primary"]
    tc = prim["decay_curve"]["t"]
    num = prim["decay_curve"]["num"]
    ref = prim["decay_curve"]["ref"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(tc, num, "o-", ms=3, lw=1.2, label="numerical E(t)/E(0)")
    ax[0].plot(tc, ref, "k--", lw=1.2, label=r"exact $e^{-4\nu t}$")
    ax[0].set_xlabel("t"); ax[0].set_ylabel("E(t)/E(0)")
    ax[0].set_title("Kinetic-energy decay, 128$\\times$128, dt=0.01")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].semilogy(tc, np.maximum(np.abs(np.array(num) - np.array(ref)), 1e-18),
                   "-", lw=1.2, color="tab:red")
    ax[1].axhline(0.02, color="gray", ls=":", label="tolerance 2%")
    ax[1].set_xlabel("t"); ax[1].set_ylabel("|num $-$ ref| (log)")
    ax[1].set_title("absolute deviation of decay ratio")
    ax[1].legend(); ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(_HERE / "fig_decay.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ---- fig 3: convergence / sensitivity -------------------------------
    runs = R["runs"]
    labels = ["64$\\times$64\ndt=0.01", "128$\\times$128\ndt=0.01",
              "128$\\times$128\ndt=0.005"]
    keys = ["baseline_64", "primary", "dt_half"]
    linf = [runs[k]["rel_error"]["linf_u"] for k in keys]
    pt = [runs[k]["rel_error"]["u_at_pi2_0"] for k in keys]
    er = [runs[k]["rel_error"]["energy_ratio"] for k in keys]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = np.arange(3)
    ax.bar(xs - 0.2, linf, width=0.4, label=r"$L_\infty$ error of u (vs $U_0$=1)")
    ax.bar(xs, pt, width=0.4, label="rel. error u($\\pi$/2,0)")
    ax.bar(xs + 0.2, er, width=0.4, label="rel. error E(t)/E(0)")
    ax.set_yscale("log")
    ax.axhline(0.02, color="red", ls=":", label="predeclared tolerance 2%")
    ax.set_xticks(xs, labels)
    ax.set_ylabel("error (log scale)")
    ax.set_title("TP-TAYLOR-GREEN-2D: all errors at machine precision")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(_HERE / "fig_convergence.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print("figures written:",
          [p.name for p in _HERE.glob("fig_*.png")])


if __name__ == "__main__":
    main()
