#!/usr/bin/env python
"""R2 stability probe: search for a Re=1000 config that is BOTH stable for the
full 9000 steps AND converges to the 2-D literature C_D = 1.00.

Strategy (no new solver code): raise the lattice diameter (raises tau = 0.5 +
3*u_in*D/Re, i.e. moves away from the BGK stability floor) and/or add a small
Smagorinsky term.  Probe #1 established cs=0.05 (D=20/24) diverges at the first
vortex shedding and cs=0.20 (D=24) over-damps to C_D=0.62, so we test the
higher-diameter / low-cs corner of the space.

Usage (cluster):
    python probe_r2.py --steps 9000 --out probe_r2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.lbm_bem_cross.lbm import LBMConfig, CylinderLBM  # noqa: E402
from tensorphysics.lbm_bem_cross import _kernel  # noqa: E402


def probe(tag, re, diameter, u_in, cs, steps, probe_every=500):
    cfg = LBMConfig(re=re, diameter=diameter, u_in=u_in, up_d=12.0, down_d=20.0,
                    half_width_d=12.0, les_cs=cs, backend="auto", label=tag)
    sim = CylinderLBM(cfg)
    t0 = time.time()
    sim.run(steps, probe_every=probe_every)
    wall = time.time() - t0
    diverged = bool(np.isnan(sim.f).any()) or bool(np.isnan(sim.rho).any())
    cds = [float(q["cd"]) for q in sim.probe]
    tail = cds[-10:] if len(cds) >= 10 else cds
    rec = {
        "tag": tag, "re": re, "diameter": diameter, "u_in": u_in, "cs": cs,
        "steps": steps, "backend": sim.backend,
        "nx": int(cfg.nx), "ny": int(cfg.ny), "nodes": int(cfg.nx * cfg.ny),
        "tau": round(float(cfg.tau), 5), "diverged": diverged,
        "cd_first": cds[0] if cds else None,
        "cd_last": cds[-1] if cds else None,
        "cd_tail10": float(np.nanmean(tail)) if tail else None,
        "cd_all": float(np.nanmean(cds)) if cds else None,
        "wall_s": round(wall, 1), "ms_per_step": round(1000.0 * wall / steps, 2),
        "cd_history": cds,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "cd_history"}), flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--out", default="probe_r2.json")
    ap.add_argument("--only", default="", help="run only this tag (for parallel jobs)")
    a = ap.parse_args()
    out = {"c_kernel_available": bool(_kernel.available()),
           "c_kernel_error": _kernel.build_error(), "steps": a.steps, "runs": []}
    # (tag, diameter, u_in, cs)
    candidates = [
        ("d40_cs000", 40, 0.08, 0.00),   # highest tau, pure laminar (cleanest)
        ("d32_cs000", 32, 0.08, 0.00),   # higher tau, pure laminar
        ("d32_cs010", 32, 0.08, 0.10),   # higher tau + mild LES
        ("d24_cs015", 24, 0.08, 0.15),   # probe#1-stable corner (over-damp check)
    ]
    for tag, d, u, cs in candidates:
        if a.only and tag != a.only:
            continue
        r = probe(tag, 1000.0, d, u, cs, a.steps, a.probe_every)
        out["runs"].append(r)
    with open(os.path.join(HERE, a.out), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
