#!/usr/bin/env python3
"""Figures for the TP-DRAG-CYLINDER-RE100 round-2 report (zero hand-copy).

Reads ``legs/*.json`` (per-leg numeric surface written by ``run.py``) and the
field snapshot written by ``snapshot.py``; writes ``fig*.png`` next to this
file and ``figures.json`` with every number that appears in the plots.

    python benchmarks/TP-DRAG-CYLINDER-RE100/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
LEGS = HERE / "legs"
CD_REF = 1.31
REL_TOL = 0.05

ORDER = ["d16_ctrl", "d16_p05", "d16_p20", "d16_p05_design", "d24_p05", "d32_p05"]
LABEL = {
    "d16_ctrl": "d=16 control (no kick)",
    "d16_p05": "d=16 kick 5%",
    "d16_p20": "d=16 kick 20%",
    "d16_p05_design": "d=16 kick 5%, design domain",
    "d24_p05": "d=24 kick 5%",
    "d32_p05": "d=32 kick 5%",
}
COLOR = {
    "d16_ctrl": "#888888", "d16_p05": "#1f77b4", "d16_p20": "#17becf",
    "d16_p05_design": "#2ca02c", "d24_p05": "#d62728", "d32_p05": "#9467bd",
}


def load_legs() -> dict:
    out = {}
    for name in ORDER:
        p = LEGS / f"{name}.json"
        if p.exists():
            with open(p) as fh:
                out[name] = json.load(fh)
    return out


def time_units(leg: dict) -> np.ndarray:
    steps = np.array(leg["step_history"], dtype=float)
    return steps * leg["u_in"] / leg["diameter_nodes"]


def fig_cd(legs: dict, numbers: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.axhspan(CD_REF * (1 - REL_TOL), CD_REF * (1 + REL_TOL), color="#ffe9b0",
               alpha=0.8, label=f"reference {CD_REF} ± 5 %")
    ax.axhline(CD_REF, color="#b8860b", lw=1.2, ls="--")
    for name, leg in legs.items():
        t = time_units(leg)
        # primary = wall-force integral (direct physical drag); the
        # momentum-exchange (domain-boundary) value is the dashed cross-check
        ax.plot(t, leg["cd_wall_history"], lw=1.1, color=COLOR[name],
                label=LABEL[name])
        if name == "d16_p05":
            ax.plot(t, leg["cd_history"], lw=0.8, ls="--", color=COLOR[name],
                    alpha=0.65, label="d=16 kick 5% (momentum-exchange x-check)")
        a = leg["analysis"]
        numbers.setdefault("cd_period_mean", {})[name] = a["cd_period_mean"]
        numbers.setdefault("strouhal", {})[name] = a["strouhal"]
        numbers.setdefault("cd_tail10", {})[name] = a["cd_tail10"]
        numbers.setdefault("cd_wall_period_mean", {})[name] = a["cd_wall_period_mean"]
    ax.set_xlabel("t U / D")
    ax.set_ylabel(r"$C_D$ (wall integral, block average)")
    ax.set_title("Drag coefficient history, Re = 100 (LBM, D2Q9 reg-BGK); "
                 "solid = wall integral, dashed = momentum exchange")
    ax.set_ylim(0.95, 1.75)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "fig2_cd_history.png", dpi=150)
    plt.close(fig)


def fig_cl(legs: dict, numbers: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for name, leg in legs.items():
        t = time_units(leg)
        axes[0].plot(t, leg["cl_history"], lw=0.8, color=COLOR[name], label=LABEL[name])
    axes[0].set_xlabel("t U / D")
    axes[0].set_ylabel(r"$C_L$ (block average)")
    axes[0].set_title("Lift history: instability growth and limit cycle")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    for name, leg in legs.items():
        if name == "d16_ctrl":
            continue
        t = time_units(leg)
        axes[1].semilogy(t, np.maximum(np.abs(leg["cl_history"]), 1e-12), lw=0.8,
                         color=COLOR[name], label=LABEL[name])
    axes[1].set_xlabel("t U / D")
    axes[1].set_ylabel(r"$|C_L|$ (log)")
    axes[1].set_title("Exponential growth of the asymmetric mode")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "fig3_cl_history.png", dpi=150)
    plt.close(fig)


def fig_field(numbers: dict) -> None:
    snap = LEGS / "snapshot_d16_p05.npz"
    if not snap.exists():
        return
    z = np.load(snap)
    u = z["u"].astype(np.float64)
    v = z["v"].astype(np.float64)
    solid = z["solid"]
    cx0, cy0 = float(z["cx0"]), float(z["cy0"])
    D = float(z["diameter"])
    u_in = float(z["u_in"])
    speed = np.hypot(u, v) / u_in
    dx = 1.0
    omega = (np.gradient(v, dx, axis=1) - np.gradient(u, dx, axis=0)) * D / u_in
    omega = np.where(solid, np.nan, omega)

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.4))
    ext = [0, u.shape[1], 0, u.shape[0]]
    im = axes[0].imshow(speed, origin="lower", extent=ext, cmap="viridis",
                        vmin=0.0, vmax=1.5)
    axes[0].set_title(f"|u|/U_in, Re = 100, d = 16, kick 5 pct, "
                      f"t = {z['steps'] * u_in / D:.0f} D/U")
    axes[0].set_xlabel("x (lattice)")
    axes[0].set_ylabel("y (lattice)")
    fig.colorbar(im, ax=axes[0], label="|u|/U_in")

    x0, x1 = int(cx0 - 2 * D), int(cx0 + 14 * D)
    y0, y1 = int(cy0 - 3 * D), int(cy0 + 3 * D)
    im2 = axes[1].imshow(omega[y0:y1, x0:x1], origin="lower",
                         extent=[x0, x1, y0, y1], cmap="RdBu_r", vmin=-8, vmax=8)
    circ = plt.Circle((cx0, cy0), 0.5 * D, color="k", fill=False, lw=1.0)
    axes[1].add_patch(circ)
    axes[1].set_title(r"vorticity $\omega D / U_{in}$ (near wake)")
    axes[1].set_xlabel("x (lattice)")
    axes[1].set_ylabel("y (lattice)")
    fig.colorbar(im2, ax=axes[1], label=r"$\omega D/U_{in}$")
    fig.tight_layout()
    fig.savefig(HERE / "fig1_velocity_field.png", dpi=150)
    plt.close(fig)
    numbers["snapshot"] = {"steps": int(z["steps"]),
                           "time_units": float(z["steps"] * u_in / D),
                           "max_speed_over_uin": float(np.nanmax(speed))}


def fig_cp(numbers: dict) -> None:
    p = LEGS / "snapshot_cp.json"
    if not p.exists():
        return
    with open(p) as fh:
        s = json.load(fh)
    th = np.array(s["theta"])
    if "cp_mean" not in s:            # round-2 v1 snapshot (instantaneous only)
        s["cp_mean"] = s["cp"]
        s["cp_std"] = [0.0] * len(th)
        s["cp_mean_rho_ref"] = s["cp"]
    cp = np.array(s["cp_mean"])
    cp_sd = np.array(s["cp_std"])
    cp_ref = np.array(s["cp_mean_rho_ref"])
    pot = 1.0 - 4.0 * np.sin(th) ** 2
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.fill_between(np.degrees(th), cp_ref - cp_sd, cp_ref + cp_sd, color="#1f77b4",
                    alpha=0.18, label=r"LBM $\pm 1\sigma$ over 5 periods")
    ax.plot(np.degrees(th), cp_ref, lw=1.5, color="#1f77b4",
            label="LBM time mean (d=16, $\\rho_\\infty$ reference)")
    ax.plot(np.degrees(th), pot, lw=1.0, ls="--", color="#888888",
            label=r"potential flow $1-4\sin^2\theta$")
    ax.axhline(1.0, color="#b8860b", lw=0.8, ls=":")
    ax.set_xlabel(r"$\theta$ (deg, 0 = front stagnation point)")
    ax.set_ylabel(r"$C_p$")
    ax.set_title("Time-averaged surface pressure coefficient at Re = 100")
    ax.set_ylim(-2.2, 1.4)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(HERE / "fig4_cp_distribution.png", dpi=150)
    plt.close(fig)
    numbers["cp"] = {
        "cp_stagnation_mean": float(cp_ref[0]),
        "cp_stagnation_mean_rho1": float(cp[0]),
        "cp_stagnation_std": float(cp_sd[0]),
        "cp_min_mean": float(np.nanmin(cp_ref)),
        "theta_of_cp_min_deg": float(np.degrees(th[int(np.nanargmin(cp_ref))])),
        "rho_inf": s.get("rho_inf"),
        "n_samples": s.get("n_cp_samples"),
    }


def fig_convergence(legs: dict, numbers: dict) -> None:
    ds, cds, names = [], [], []
    for name in ("d16_p05", "d24_p05", "d32_p05"):
        if name in legs:
            ds.append(legs[name]["diameter_nodes"])
            cds.append(legs[name]["analysis"]["cd_wall_period_mean"])
            names.append(name)
    if not ds:
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.axhspan(CD_REF * (1 - REL_TOL), CD_REF * (1 + REL_TOL), color="#ffe9b0",
               alpha=0.8, label="reference ± 5 %")
    ax.axhline(CD_REF, color="#b8860b", ls="--", lw=1.2)
    ax.plot(ds, cds, "o-", color="#d62728", label="LBM period mean")
    for d, c, n in zip(ds, cds, names):
        ax.annotate(f"{c:.3f}", (d, c), textcoords="offset points",
                    xytext=(6, -10), fontsize=8)
    if "d16_ctrl" in legs:
        ax.axhline(legs["d16_ctrl"]["analysis"]["cd_wall_period_mean"],
                   color="#888888", ls=":", lw=1.2,
                   label="symmetric branch (control)")
    ax.set_xlabel("lattice diameter D (nodes)")
    ax.set_ylabel(r"$\langle C_D \rangle$")
    ax.set_title("Grid sensitivity of the time-averaged drag")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig5_grid_convergence.png", dpi=150)
    plt.close(fig)
    numbers["grid_convergence"] = {n: {"d": d, "cd": c} for n, d, c in zip(names, ds, cds)}


def main() -> int:
    legs = load_legs()
    if not legs:
        raise SystemExit("no legs/*.json found -- run run.py first")
    numbers: dict = {}
    fig_cd(legs, numbers)
    fig_cl(legs, numbers)
    fig_field(numbers)
    fig_cp(numbers)
    fig_convergence(legs, numbers)
    with open(HERE / "figures.json", "w") as fh:
        json.dump(numbers, fh, indent=2)
    print(json.dumps(numbers, indent=2)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
