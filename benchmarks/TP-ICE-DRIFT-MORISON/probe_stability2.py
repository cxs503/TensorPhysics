#!/usr/bin/env python
"""Focused stability probe #2 for the Re=1000 cylinder LBM (R2).

Probe #1 established:
  * cs=0.05 (D=20 or D=24) diverges right after the first vortex shedding
    (~1500-2000 steps) -- the shedding, not just tau, triggers the blow-up.
  * u_in=0.12 diverges immediately (higher Ma^2 is worse).
  * cs=0.20 (D=24) is stable but over-damps: C_D falls 1.32 -> 0.62 (not 1.0).

This probe searches the (diameter, les_cs) space for a configuration that is
both stable AND converges to the 2-D literature C_D = 1.00 at Re=1000.

Usage (cluster):
    python probe_stability2.py --steps 9000 --out probe_results2.json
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


def probe(re: float, diameter: int, u_in: float, les_cs: float,
          total_steps: int, probe_every: int = 500) -> dict:
    cfg = LBMConfig(re=re, diameter=diameter, u_in=u_in, up_d=12.0, down_d=20.0,
                    half_width_d=12.0, les_cs=les_cs, backend="auto",
                    label=f"probe2-re{re:g}-d{diameter}-u{u_in}-cs{les_cs}")
    sim = CylinderLBM(cfg)
    t0 = time.time()
    sim.run(total_steps, probe_every=probe_every)
    wall = time.time() - t0
    diverged = bool(np.isnan(sim.f).any()) or bool(np.isnan(sim.rho).any())
    cds = [float(q["cd"]) for q in sim.probe]
    tail = cds[-10:] if len(cds) >= 10 else cds
    return {
        "diameter": diameter, "u_in": u_in, "les_cs": les_cs,
        "nx": int(cfg.nx), "ny": int(cfg.ny), "nodes": int(cfg.nx * cfg.ny),
        "tau": round(float(cfg.tau), 5),
        "diverged": diverged,
        "cd_first": cds[0] if cds else float("nan"),
        "cd_last": cds[-1] if cds else float("nan"),
        "cd_tail10": float(np.nanmean(tail)) if tail else float("nan"),
        "wall_s": round(wall, 1),
        "cd_history": cds,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--out", type=str, default="probe_results2.json")
    args = ap.parse_args()

    out = {
        "c_kernel_available": bool(_kernel.available()),
        "c_kernel_error": _kernel.build_error(),
        "steps": args.steps,
        "runs": [],
    }

    # (label, diameter, u_in, les_cs)
    candidates = [
        ("d24_cs010", 24, 0.08, 0.10),
        ("d24_cs015", 24, 0.08, 0.15),
        ("d32_cs005", 32, 0.08, 0.05),
        ("d32_cs010", 32, 0.08, 0.10),
    ]
    for label, d, u, cs in candidates:
        r = probe(1000.0, d, u, cs, args.steps, args.probe_every)
        r["label"] = label
        out["runs"].append(r)
        print(f"[{label}] D={d} u={u} cs={cs} tau={r['tau']} "
              f"div={r['diverged']} cdT10={r['cd_tail10']:.4f} "
              f"wall={r['wall_s']}s", flush=True)

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
