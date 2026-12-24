#!/usr/bin/env python3
"""Smoke test: corrected solver, coarse grid, short run."""
import sys, time
from pathlib import Path
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from solver import BoussinesqCavityFixed


def run(nx, Ra, Pr=0.71, t_final=2.0, dt=None, safety=0.5):
    s = BoussinesqCavityFixed(nx, nx, Ra, Pr)
    h = s.h
    if dt is None:
        dt = safety * h ** 2 / (4.0 * max(Pr, 1.0))
    t = 0.0
    step = 0
    t0 = time.time()
    while t < t_final:
        s.step(dt)
        t += dt
        step += 1
        if step % 2000 == 0:
            print(f"  t={t:.4f} step={step} Nu={s.nusselt():.4f} "
                  f"u_max={s.max_velocity():.3f}", flush=True)
    el = time.time() - t0
    print(f"DONE nx={nx} Ra={Ra:.0f} t={t:.4f} steps={step} "
          f"dt={dt:.3e} elapsed={el:.1f}s")
    print(f"  Nu={s.nusselt():.4f}  Nu1={s.nusselt(order=1):.4f}")
    print(f"  u_max_mid={s.max_u_midline():.4f}  v_max_mid={s.max_v_midline():.4f}")
    print(f"  max_div={s.max_divergence():.3e}")
    return s


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=32)
    ap.add_argument("--Ra", type=float, default=1e4)
    ap.add_argument("--t", type=float, default=2.0)
    a = ap.parse_args()
    run(a.nx, a.Ra, t_final=a.t)
