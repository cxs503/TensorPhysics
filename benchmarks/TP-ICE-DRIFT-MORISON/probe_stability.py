#!/usr/bin/env python
"""Full-length stability probe for the Re=1000 cylinder LBM (R2).

Runs the reproduction config (expected to diverge, per R1) plus candidate
fixes for the full 9000 steps and writes a JSON summary.  The goal is to find
a robustly-stable configuration that resolves the design-consistent Re=1000
(where the 2-D literature C_D = 1.00 anchor sits) so the Morison force maps
to ~500 N within 5%.

Usage (cluster):
    python probe_stability.py --steps 9000 --out probe_results.json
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
                    label=f"probe-re{re:g}-d{diameter}-u{u_in}-cs{les_cs}")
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
        "cd_all": float(np.nanmean(cds)) if cds else float("nan"),
        "wall_s": round(wall, 1),
        "ms_per_step": round(1000.0 * wall / total_steps, 2),
        "cd_history": cds,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--out", type=str, default="probe_results.json")
    args = ap.parse_args()

    out = {
        "c_kernel_available": bool(_kernel.available()),
        "c_kernel_error": _kernel.build_error(),
        "steps": args.steps,
        "runs": [],
    }

    # (label, diameter, u_in, les_cs)
    candidates = [
        ("repro_current", 20, 0.08, 0.05),   # R1 config (expected to diverge)
        ("finer_d24",     24, 0.08, 0.05),   # finer grid only
        ("u012_d20",      20, 0.12, 0.05),   # higher u_in only
        ("finer_u012",    24, 0.12, 0.05),   # finer + higher u_in
        ("finer_cs020",   24, 0.08, 0.20),   # finer + strong LES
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
