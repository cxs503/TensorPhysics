"""Generate the four figures for the p9047seed-n09 power-identity report.

Figures
-------
1. ``fig_power_channels.png`` -- the three power channels (P_mech, P_lat, P_neq)
   per case, showing that P_neq is a real, measurable channel.
2. ``fig_negative_control.png`` -- the energy residual with and without P_neq
   (the C5 attribution test).
3. ``fig_momentum_closure.png`` -- the momentum residual (C3: stays at
   round-off with the power identity on).
4. ``fig_energy_convergence.png`` -- the energy residual vs grid n (C4:
   Richardson order and monotonicity).

All numbers are read from the JSON written by the audit script (zero hand-typing).
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "p9047seed_n09"
OUT.mkdir(parents=True, exist_ok=True)


def _load():
    path = OUT / "verification.json"
    if not path.exists():
        raise FileNotFoundError(f"run the audit script first: {path}")
    return json.loads(path.read_text())


def fig_power_channels(rec):
    """The three power channels per case."""
    cases = rec["cases"]
    names = [n for n in ("floe_drift_decay", "ice_field_shear", "ship_ice_push")
             if n in cases]
    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for k, (key, lab, col) in enumerate([
            ("iface_power_mech", "P_mech (dP.u_w)", "tab:blue"),
            ("iface_power_lat", "P_lat (E_i corr)", "tab:orange"),
            ("iface_power_neq", "P_neq (mech-lat)", "tab:red")]):
        ys = [cases[n][key] for n in names]
        ax.bar(x + (k - 1) * w, ys, width=w, label=lab, color=col)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n", 1) for n in names], fontsize=8)
    ax.set_ylabel("interface power (lattice units, audit window)")
    ax.set_title("Power-identity channels: P_mech, P_lat, P_neq = P_mech - P_lat")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_power_channels.png", dpi=140)
    plt.close(fig)


def fig_negative_control(rec):
    """Energy residual with and without P_neq (C5)."""
    nc = rec["negative_control"]
    names = list(nc["per_case"].keys())
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    res_off = [nc["per_case"][n]["res_without_neq"] for n in names]
    res_on = [nc["per_case"][n]["res_with_neq"] for n in names]
    base = [nc["per_case"][n]["n07_baseline"] for n in names]
    ax.bar(x - w / 2, res_off, width=w, label="without P_neq (n07 budget)",
           color="tab:red")
    ax.bar(x + w / 2, res_on, width=w, label="with P_neq booked",
           color="tab:blue")
    for i, b in enumerate(base):
        ax.plot([i - w / 2, i + w / 2], [b, b], "k--", lw=1)
    ax.plot([], [], "k--", lw=1, label="n07 baseline")
    ax.axhline(0.05, ls=":", c="0.5", lw=1, label="criterion 5 %")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n", 1) for n in names], fontsize=8)
    ax.set_ylabel("energy residual (calibrated)")
    ax.set_title("C5 negative control: P_neq off reproduces the n07 residual")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_negative_control.png", dpi=140)
    plt.close(fig)


def fig_momentum_closure(rec):
    """Momentum residual per case (C3)."""
    cases = rec["cases"]
    names = [n for n in ("floe_drift_decay", "ice_field_shear", "ship_ice_push",
                         "negative_control_lbm_only") if n in cases]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ys = [max(cases[n]["momentum_residual"], 1e-17) for n in names]
    ax.bar(x, ys, color="tab:green")
    ax.axhline(1e-10, ls="--", c="k", lw=1, label="criterion 1e-10")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n", 1) for n in names], fontsize=7)
    ax.set_ylabel("relative momentum residual")
    ax.set_title("C3: momentum contract stays at round-off (power identity on)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_momentum_closure.png", dpi=140)
    plt.close(fig)


def fig_energy_convergence(rec):
    """Energy residual vs grid n (C4)."""
    conv = rec.get("energy_convergence", {})
    if not conv:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for name, data in conv.items():
        ns = data["n"]
        res = data["residual"]
        ax.plot(ns, res, marker="o", label=name)
    ax.axhline(0.05, ls="--", c="k", lw=1, label="criterion 5 %")
    ax.set_xlabel("grid n")
    ax.set_ylabel("energy residual (calibrated)")
    ax.set_title("C4: energy residual vs grid (Richardson order in JSON)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_energy_convergence.png", dpi=140)
    plt.close(fig)


def main():
    rec = _load()
    fig_power_channels(rec)
    fig_negative_control(rec)
    fig_momentum_closure(rec)
    fig_energy_convergence(rec)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
