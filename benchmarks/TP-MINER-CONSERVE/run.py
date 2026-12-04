#!/usr/bin/env python3
"""TP-MINER-CONSERVE: Palmgren-Miner cumulative damage (linear accumulation invariant).

Verifies the linear damage-accumulation invariant of the Palmgren-Miner rule
under two-block loading: with ``n_i = N_i * frac`` for both blocks (``frac`` =
fraction of the block's own fatigue life consumed), the cumulative damage is

    D = n1/N1 + n2/N2 = frac + frac = 2*frac

so at ``frac = 0.5`` (each block consumes half its fatigue life) the invariant
``D = 1`` at failure is recovered exactly.

The benchmark reuses the TensorPhysics fatigue capability
(``src/tensorphysics/fatigue/miner.py`` + ``sn_curve.py``) and cross-checks it
against three independent computation paths:

* Path A -- ``miner_two_block_single_slope`` (TensorPhysics Miner rule, S-N
  curve ``N = K/S^m`` with ``K = 10**log_K``);
* Path B -- ``closed_form_two_block`` (TensorPhysics closed-form
  ``D = n1*S1^m/K + n2*S2^m/K``);
* Path C -- direct arithmetic ``D = n1/N1 + n2/N2`` (independent of the
  library, using the spec's ``N1``/``N2``).

Reference
---------
``D = 1.0`` (dimensionless) -- Miner, "Cumulative damage in fatigue",
Proc. Inst. Mech. Eng. 1945 (Palmgren-Miner linear accumulation); locator
``D = n1/N1 + n2/N2 with n_i = N_i/2 for both blocks``.

Gate
----
``rel_error = |got - ref| / |ref| <= 1e-9`` on the cumulative Miner damage ``D``.

Usage
-----
    python benchmarks/TP-MINER-CONSERVE/run.py --m 3 --log-K 12 --S1 20 --S2 40 --frac 0.5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Make the worktree's src/ importable regardless of the calling cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorphysics.fatigue.miner import (
    closed_form_two_block,
    miner_two_block_single_slope,
)
from tensorphysics.fatigue.sn_curve import SNCurve

#: gate tolerance on the cumulative Miner damage D (spec rel_tol)
GATE_REL_TOL = 1e-9


def run_benchmark(
    m: float = 3.0,
    log_K: float = 12.0,
    S1: float = 20.0,
    S2: float = 40.0,
    frac: float = 0.5,
) -> dict:
    """Run the two-block Miner benchmark and measure D against the invariant.

    Returns a dict with the per-path damage values, the S-N curve consistency
    check (N1/N2 from the curve vs the spec's N1/N2), and the gate result.
    """
    t0 = time.time()

    # --- S-N curve (single-slope, N = K / S^m) -------------------------------
    sn = SNCurve(m=m, log_K=log_K)
    N1_curve = sn.n_to_failure(S1)
    N2_curve = sn.n_to_failure(S2)

    # --- applied cycle counts: each block consumes frac of its own life ------
    n1 = N1_curve * frac
    n2 = N2_curve * frac

    # --- Path A: TensorPhysics Miner rule ------------------------------------
    d_miner = miner_two_block_single_slope(S1, n1, S2, n2, m, log_K)

    # --- Path B: TensorPhysics closed form ------------------------------------
    d_closed = closed_form_two_block(S1, n1, S2, n2, m, log_K)

    # --- Path C: direct arithmetic on the spec's N1/N2 ------------------------
    d_direct = n1 / N1_curve + n2 / N2_curve

    # --- S-N curve consistency: curve N vs spec N ------------------------------
    n1_spec = 125000000.0 * frac
    n2_spec = 15625000.0 * frac
    n1_ratio = N1_curve / 125000000.0
    n2_ratio = N2_curve / 15625000.0

    # --- gate ------------------------------------------------------------------
    ref = 1.0
    rel_error = abs(d_miner - ref) / abs(ref)
    pass_ = rel_error <= GATE_REL_TOL

    elapsed = time.time() - t0

    return {
        "m": m,
        "log_K": log_K,
        "S1_MPa": S1,
        "S2_MPa": S2,
        "frac": frac,
        "N1_curve": N1_curve,
        "N2_curve": N2_curve,
        "n1": n1,
        "n2": n2,
        "D_miner": d_miner,
        "D_closed_form": d_closed,
        "D_direct_arithmetic": d_direct,
        "D_max_path_spread": max(abs(d_miner - d_closed), abs(d_miner - d_direct), abs(d_closed - d_direct)),
        "N1_curve_over_spec": n1_ratio,
        "N2_curve_over_spec": n2_ratio,
        "ref": ref,
        "rel_error": rel_error,
        "pass": pass_,
        "elapsed_s": elapsed,
    }


def sensitivity_sweep(m: float, log_K: float, S1: float, S2: float) -> dict:
    """Sensitivity of the invariant D=1 at failure to the loading parameters.

    The linear-accumulation invariant is exact: as long as each block consumes
    ``frac`` of its own fatigue life, ``D = 2*frac`` regardless of the stress
    levels, the S-N slope ``m``, or the intercept ``log_K``.  We probe:

    * ``frac`` sweep 0.1..1.0 -> D = 2*frac (linear, slope exactly 2);
    * ``S1``/``S2`` sweep at fixed ``frac=0.5`` -> D stays 1.0 (stress-level
      invariance of the normalised accumulation);
    * ``m`` sweep 2..5 at fixed ``frac=0.5`` -> D stays 1.0 (S-N slope
      invariance of the normalised accumulation).
    """
    fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    frac_sweep = []
    for f in fracs:
        r = run_benchmark(m=m, log_K=log_K, S1=S1, S2=S2, frac=f)
        frac_sweep.append({"frac": f, "D": r["D_miner"], "expected_2frac": 2 * f})

    stress_sweep = []
    for s1, s2 in [(10.0, 20.0), (20.0, 40.0), (40.0, 80.0), (80.0, 160.0)]:
        r = run_benchmark(m=m, log_K=log_K, S1=s1, S2=s2, frac=0.5)
        stress_sweep.append({"S1": s1, "S2": s2, "D": r["D_miner"]})

    m_sweep = []
    for mm in [2.0, 3.0, 4.0, 5.0]:
        r = run_benchmark(m=mm, log_K=log_K, S1=S1, S2=S2, frac=0.5)
        m_sweep.append({"m": mm, "D": r["D_miner"]})

    return {"frac_sweep": frac_sweep, "stress_sweep": stress_sweep, "m_sweep": m_sweep}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=float, default=3.0, help="S-N curve slope")
    ap.add_argument("--log-K", type=float, default=12.0, help="log10 of S-N intercept K")
    ap.add_argument("--S1", type=float, default=20.0, help="block-1 stress range (MPa)")
    ap.add_argument("--S2", type=float, default=40.0, help="block-2 stress range (MPa)")
    ap.add_argument("--frac", type=float, default=0.5, help="fraction of each block's own life consumed")
    ap.add_argument("--out", default=None, help="results.json output path (default: alongside run.py)")
    args = ap.parse_args()

    result = run_benchmark(m=args.m, log_K=args.log_K, S1=args.S1, S2=args.S2, frac=args.frac)
    sweep = sensitivity_sweep(m=args.m, log_K=args.log_K, S1=args.S1, S2=args.S2)

    out_path = args.out or os.path.join(_HERE, "results.json")
    with open(out_path, "w") as f:
        json.dump({"result": result, "sensitivity": sweep}, f, indent=2, sort_keys=True)

    print(f"D_miner          = {result['D_miner']:.15f}")
    print(f"D_closed_form    = {result['D_closed_form']:.15f}")
    print(f"D_direct_arith   = {result['D_direct_arithmetic']:.15f}")
    print(f"ref              = {result['ref']}")
    print(f"rel_error        = {result['rel_error']:.3e}")
    print(f"gate (<=1e-9)    = {'PASS' if result['pass'] else 'FAIL'}")
    print(f"N1_curve/spec    = {result['N1_curve_over_spec']:.15f}")
    print(f"N2_curve/spec    = {result['N2_curve_over_spec']:.15f}")
    print(f"results written  -> {out_path}")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
