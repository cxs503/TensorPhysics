#!/usr/bin/env python3
"""Check pressure drift over time for Ra=1e4."""
import sys
from pathlib import Path
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver import BoussinesqCavityFixed


def main():
    nx = 32
    Ra, Pr = 1e4, 0.71
    s = BoussinesqCavityFixed(nx, nx, Ra, Pr)
    h = s.h
    dt = 0.5 * h ** 2 / (4.0 * max(Pr, 1.0))
    t = 0.0
    # record p.mean() and p.max()-p.min() and per-step phi magnitude
    for target in [0.2, 0.5, 1.0, 2.0, 4.0]:
        while t < target - 1e-12:
            s.step(dt)
            t += dt
        print(f"t={t:.3f}  Nu={s.nusselt():.4f}  u_max={s.max_velocity():.3f}  "
              f"p_mean={s.p.mean():.4e}  p_range={s.p.max()-s.p.min():.4e}")


if __name__ == "__main__":
    main()
