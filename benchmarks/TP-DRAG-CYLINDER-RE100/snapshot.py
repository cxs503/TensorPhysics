#!/usr/bin/env python3
"""Field snapshot + time-averaged surface pressure of the perturbed Re=100 leg.

Runs the d=16 perturbed leg for 120 convective time units (long enough for the
vortex street to be fully developed), then samples the surface pressure
distribution every probe block over the last 30 time units (~5 shedding
periods) and stores both the final field and the time-averaged ``Cp(theta)``.

The free-stream density is measured at the inlet column and used as the
reference density of ``Cp`` (using exactly 1.0 biases every Cp by ~0.05 at this
lattice Mach number, which is what the round-1 report mistook for a
discretisation error).

    python benchmarks/TP-DRAG-CYLINDER-RE100/snapshot.py

Writes ``legs/snapshot_d16_p05.npz`` and ``legs/snapshot_cp.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from tensorphysics.lbm_bem_cross.lbm import LBMConfig, CylinderLBM  # noqa: E402

N_TIME = 120.0
N_TIME_CP = 30.0
DIAMETER = 16
PERTURBATION = 0.05


def main() -> int:
    cfg = LBMConfig(re=100.0, diameter=DIAMETER, u_in=0.08, up_d=12.0,
                    down_d=20.0, half_width_d=12.0, les_cs=0.0,
                    perturbation=PERTURBATION, backend="auto",
                    label="drag-re100-snapshot")
    sim = CylinderLBM(cfg)
    steps_per_time = cfg.diameter / cfg.u_in
    probe_every = int(round(0.25 * steps_per_time))
    n_spin = int(round((N_TIME - N_TIME_CP) * steps_per_time))
    n_tail = int(round(N_TIME_CP * steps_per_time))
    sim.run(n_spin, probe_every=probe_every)
    thq = np.linspace(0.0, 2.0 * np.pi, 181)
    cp_samples = []
    probe_tail = []
    for _ in range(n_tail // probe_every):
        sim.step(probe_every)
        fx = sim._force_acc[0] / max(sim._force_n, 1)
        fy = sim._force_acc[1] / max(sim._force_n, 1)
        probe_tail.append({"step": int(sim.step_count),
                           "cd": float(fx / (sim.q_inf * cfg.diameter)),
                           "cl": float(fy / (sim.q_inf * cfg.diameter))})
        sim._force_acc[:] = 0.0
        sim._force_n = 0
        _, cp = sim.wall_pressure(thq)
        cp_samples.append(cp)
    cp_samples = np.array(cp_samples, dtype=float)
    cp_mean = np.nanmean(cp_samples, axis=0)
    cp_std = np.nanstd(cp_samples, axis=0)
    rho_inf = float(sim.rho[:, 1].astype(np.float64).mean())
    out = _HERE / "legs"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "snapshot_d16_p05.npz", u=sim.u, v=sim.v,
                        rho=sim.rho, solid=sim.solid, cx0=cfg.cx0,
                        cy0=cfg.cy0, diameter=cfg.diameter, u_in=cfg.u_in,
                        steps=sim.step_count)
    q = sim.q_inf
    with open(out / "snapshot_cp.json", "w") as fh:
        json.dump({
            "theta": thq.tolist(),
            "cp_mean": cp_mean.tolist(),
            "cp_std": cp_std.tolist(),
            "cp_last": cp_samples[-1].tolist(),
            "rho_inf": rho_inf,
            "q_inf": float(q),
            "cp_mean_rho_ref": ((cp_mean * 3.0 * q + (1.0 - rho_inf)) / (3.0 * q)).tolist(),
            "n_cp_samples": int(len(cp_samples)),
            "tail_probe": probe_tail,
            "steps": int(sim.step_count),
            "diameter": DIAMETER,
            "perturbation": PERTURBATION,
            "n_time_units": N_TIME,
        }, fh, indent=2)
    print(f"[snapshot] steps={sim.step_count} rho_inf={rho_inf:.6f} "
          f"cp_mean_stag={cp_mean[0]:.4f} cp_mean_stag_rho_ref="
          f"{(cp_mean[0]*3*q + (1-rho_inf))/(3*q):.4f} cp_min={np.nanmin(cp_mean):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
