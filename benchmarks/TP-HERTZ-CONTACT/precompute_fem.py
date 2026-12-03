"""Pre-compute the FEM cross-check for TP-HERTZ-CONTACT (per-mesh, cacheable).

Runs the penalty-contact elastic indentation study on the three meshes of the
convergence family and dumps the numeric surface to
``artifacts/TP-HERTZ-CONTACT/fem_cache.json`` so that the one-command benchmark
``run.py`` can load it instead of re-running the ~2.5 min FEM solve.

Usage::

    python benchmarks/TP-HERTZ-CONTACT/precompute_fem.py --E 9e9 --nu 0.33 --R 0.01 --delta 15e-6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_indentation.verification import (
    default_config,
    run_elastic_hertz_study,
)

ART = _ROOT / "artifacts" / "TP-HERTZ-CONTACT"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--E", type=float, default=9.0e9)
    ap.add_argument("--nu", type=float, default=0.33)
    ap.add_argument("--R", type=float, default=0.01)
    ap.add_argument("--delta", type=float, default=15e-6)
    args = ap.parse_args()

    cfg = default_config(E=args.E, nu=args.nu, indenter_radius=args.R,
                         delta_max=args.delta)
    cache = {"params": {"E": args.E, "nu": args.nu, "R": args.R, "delta": args.delta}}
    for dims in ((9, 9, 4), (12, 12, 6), (18, 18, 9)):
        t0 = time.time()
        r = run_elastic_hertz_study(cfg, dims=dims)
        dt = time.time() - t0
        cache[f"{dims[0]}x{dims[1]}x{dims[2]}"] = {
            "dims": list(r["dims"]),
            "deltas_m": r["deltas_m"],
            "force_fem_N": r["force_fem_N"],
            "force_hertz_N": r["force_hertz_N"],
            "relative_error": r["relative_error"],
            "wall_seconds": dt,
        }
        print(f"  {tuple(dims)}: P_fem={r['force_fem_N'][-1]:.4f} N, "
              f"rel_err={r['relative_error'][-1] * 100:.2f}%  ({dt:.1f}s)", flush=True)

    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "fem_cache.json", "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=2, ensure_ascii=False)
    print(f"cache written: {ART / 'fem_cache.json'}")


if __name__ == "__main__":
    main()
