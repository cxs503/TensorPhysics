#!/usr/bin/env python3
"""Parameter sweep for the Hertz sphere FEM cross-check (TP-SNEDDON-PUNCH T2).

Sweeps block size (k*a), grading power and mesh family to find a setup where
(a) every mesh reproduces the Hertz closed-form force to <= 5 % and
(b) the force error decreases cleanly with mesh refinement (order >= 1.5).

Each row prints: k, power, dims, n_contact, F_fem, rel_err%.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_indentation.verification import hertz_sphere_fem_crosscheck

E, NU, R, DELTA = 9e9, 0.33, 0.01, 15e-6
A = float(np.sqrt(R * DELTA))

MESHES = [(28, 28, 8), (36, 36, 10), (48, 48, 12), (64, 64, 16)]
BLOCKS = [40, 80, 100, 160]
POWERS = [2.0, 3.0]


def main() -> None:
    for k in BLOCKS:
        for power in POWERS:
            for dims in MESHES:
                t0 = time.time()
                r = hertz_sphere_fem_crosscheck(
                    E, NU, R, DELTA, dims=dims,
                    half_width=k * A, height=k * A, power=power,
                )
                print(f"k={k} p={power:.1f} dims={dims} "
                      f"n_contact={r['n_contact_nodes']} "
                      f"F={r['force_N']:.4f} rel={r['relative_error'] * 100:.4f}% "
                      f"wall={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
