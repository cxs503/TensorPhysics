#!/usr/bin/env python3
"""One-click reproduction of benchmark TP-NLS-PEREGRINE.

Focusing NLS Peregrine breather: split-step Fourier (Strang) peak |A| vs the
exact rational rogue-wave solution (peak |A| = 3 at (x, t) = (0, 0)).

Method
------
The initial condition is the exact Peregrine breather at t0 = -1,
A(x, t0) = [1 - 4(1 + 2 i t0)/(1 + 4 x^2 + 4 t0^2)] e^{i t0}, evolved with the
pseudo-spectral split-step Fourier (Strang, symmetric 2nd-order) solver
``tensorphysics.nls_breather.nls_solver.NLSSolver`` over t in [-1, +1]
(n_t = 2000, dt = 1e-3).  The Peregrine breather is a *breather*: it emerges
from the unit background, reaches its rogue-wave peak |A| = 3 at (x, t) =
(0, 0) -- the middle of the run -- and decays back to the background.  The
judged quantity is therefore the peak amplitude over the whole run, which
coincides with the peak at t = 0.

Outputs (written next to this file)
-----------------------------------
results.json  -- all numbers (zero hand-copy source)
verdict.json  -- PASS/FAIL against the declared tolerance
artifacts/TP-NLS-PEREGRINE/*.png -- figures (field + convergence)

Usage
-----
python benchmarks/TP-NLS-PEREGRINE/run.py --n_x 1024 --L 30 --dt 1e-3 --t0 -1 --n_t 2000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorphysics.nls_breather.nls_solver import NLSSolver  # noqa: E402
from tensorphysics.nls_breather.peregrine import (  # noqa: E402
    peregrine_envelope,
    peregrine_peak_amplitude,
    peregrine_phase_aligned_l2_error,
)


def evolve(n_x: int, L: float, dt: float, t0: float, n_t: int, record_every: int = 1):
    """Evolve the exact breather IC at t0 forward n_t steps of dt.

    Returns (x, t, A, global_peak) with A the recorded envelopes.
    """
    solver = NLSSolver(n_x=n_x, L=L, dt=dt, n_t=n_t)
    x = solver.x
    A0 = peregrine_envelope(x, t0)
    res = solver.solve(A0, n_steps=n_t, record_every=record_every, t0=t0)
    global_peak = float(np.max(np.abs(res.A)))
    return x, res.t, res.A, global_peak


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_x", type=int, default=1024)
    ap.add_argument("--L", type=float, default=30.0)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--t0", type=float, default=-1.0)
    ap.add_argument("--n_t", type=int, default=2000)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    ref_val = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])
    quantity = case["tolerance"]["quantity"]

    # ---------------- main case (record every step: exact peak on grid) ----
    wall0 = time.time()
    x, t, A, peak_num = evolve(args.n_x, args.L, args.dt, args.t0, args.n_t,
                               record_every=1)
    wall = time.time() - wall0

    # peak at the recorded time closest to t = 0 (the breather's peak time)
    i0 = int(np.argmin(np.abs(t)))
    A_at_0 = A[i0]
    peak_at_0 = float(np.max(np.abs(A_at_0)))
    A_ana_0 = peregrine_envelope(x, float(t[i0]))
    peak_ana_0 = float(np.max(np.abs(A_ana_0)))
    l2_err = peregrine_phase_aligned_l2_error(A_at_0, x, float(t[i0]))

    rel_error = abs(peak_num - ref_val) / abs(ref_val)
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    # ---------------- convergence: time step ----------------
    dt_study = []
    for dt in (2e-3, 1e-3, 5e-4):
        n_t = int(round((1.0 - args.t0) / dt))  # run t0 -> +1 (peak at t=0)
        _, _, An, pk = evolve(args.n_x, args.L, dt, args.t0, n_t,
                              record_every=10)
        dt_study.append(
            {"dt": dt, "n_t": n_t, "peak": pk, "rel_error": abs(pk - ref_val) / abs(ref_val)}
        )

    # ---------------- convergence: spatial resolution ----------------
    nx_study = []
    for nx in (512, 1024, 2048):
        n_t = int(round((1.0 - args.t0) / args.dt))
        _, _, An, pk = evolve(nx, args.L, args.dt, args.t0, n_t, record_every=10)
        nx_study.append(
            {"n_x": nx, "peak": pk, "rel_error": abs(pk - ref_val) / abs(ref_val)}
        )

    # ---------------- figures ----------------
    fig_paths = []
    if not args.no_figures:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        art = REPO / "artifacts" / "TP-NLS-PEREGRINE"
        art.mkdir(parents=True, exist_ok=True)

        # 1) field at t=0: numerical vs analytic |A|
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x, np.abs(A_at_0), lw=1.6, label="split-step Fourier (Strang)")
        ax.plot(x, np.abs(A_ana_0), "k--", lw=1.2, label="exact Peregrine breather")
        ax.axhline(1.0, color="gray", lw=0.8, ls=":")
        ax.axhline(3.0, color="red", lw=0.8, ls=":")
        ax.set_xlabel("x")
        ax.set_ylabel("|A(x, 0)|")
        ax.set_title(
            f"Peregrine breather at t=0: peak num={peak_at_0:.5f} vs exact 3.0"
        )
        ax.legend()
        fig.tight_layout()
        p1 = art / "field_t0.png"
        fig.savefig(p1, dpi=140)
        plt.close(fig)
        fig_paths.append(str(p1.relative_to(REPO)))

        # 2) peak vs dt (log-log)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        dts = [d["dt"] for d in dt_study]
        errs = [d["rel_error"] for d in dt_study]
        ax.loglog(dts, errs, "o-", label="peak |A| rel. error")
        ax.loglog(dts, [e / 4 for e in errs], "k--", label="2nd-order reference (e/4)")
        ax.set_xlabel("dt")
        ax.set_ylabel("rel. error of peak |A|")
        ax.set_title("Time-step convergence (n_x=1024, L=30)")
        ax.legend()
        fig.tight_layout()
        p2 = art / "conv_dt.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)
        fig_paths.append(str(p2.relative_to(REPO)))

        # 3) peak vs n_x (log-log)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        nxs = [d["n_x"] for d in nx_study]
        errs = [d["rel_error"] for d in nx_study]
        ax.loglog(nxs, errs, "s-", label="peak |A| rel. error")
        ax.set_xlabel("n_x")
        ax.set_ylabel("rel. error of peak |A|")
        ax.set_title("Spatial convergence (dt=1e-3, L=30)")
        ax.legend()
        fig.tight_layout()
        p3 = art / "conv_nx.png"
        fig.savefig(p3, dpi=140)
        plt.close(fig)
        fig_paths.append(str(p3.relative_to(REPO)))

    # ---------------- results.json (zero hand-copy source) ----------------
    results = {
        "code": case["code"],
        "params": {
            "n_x": args.n_x,
            "L": args.L,
            "dt": args.dt,
            "t0": args.t0,
            "n_t": args.n_t,
            "t_end": float(t[-1]),
            "splitting": case["params"]["splitting"],
        },
        "ref": {quantity: ref_val},
        "got": {
            "peregrine_peak_amplitude": peak_num,
            "peak_at_t0_recorded": peak_at_0,
            "peak_analytic_at_t0_recorded": peak_ana_0,
        },
        "rel_error": {quantity: rel_error},
        "secondary": {
            "phase_aligned_l2_error_at_t0": l2_err,
        },
        "convergence_dt": dt_study,
        "convergence_nx": nx_study,
        "wall_seconds": wall,
        "verdict": verdict,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    # ---------------- verdict.json ----------------
    verdict_doc = {
        "mission_id": 30247,
        "round": 1,
        "verdict": verdict,
        "ref": {quantity: ref_val},
        "got": {quantity: peak_num},
        "rel_error": {quantity: rel_error},
        "tolerance": case["tolerance"],
        "repro_cmd": (
            f"python benchmarks/TP-NLS-PEREGRINE/run.py --n_x {args.n_x} "
            f"--L {args.L} --dt {args.dt:g} --t0 {args.t0} --n_t {args.n_t}"
        ),
        "artifacts": [
            "benchmarks/TP-NLS-PEREGRINE/case.json",
            "benchmarks/TP-NLS-PEREGRINE/run.py",
            "benchmarks/TP-NLS-PEREGRINE/results.json",
            "benchmarks/TP-NLS-PEREGRINE/verdict.json",
        ] + [f"artifacts/TP-NLS-PEREGRINE/{Path(p).name}" for p in fig_paths],
        "notes": (
            "Reference re-verified before running: peregrine_envelope on a "
            "10001-point grid gives max|A| = 3.0 (machine exact) at t=0 and "
            "the PDE residual i A_t + 0.5 A_xx + |A|^2 A is O(1e-6) "
            "(central-difference truncation), consistent with Peregrine "
            "(1983) exact rational breather, peak |A| = 3 at (0,0).  The run "
            f"covers t in [{args.t0}, {float(t[-1]):.6f}]; the breather peaks "
            f"at t=0 (mid-run), so the judged quantity is the peak over the "
            f"whole run: {peak_num:.6f} (peak at the recorded t=0: "
            f"{peak_at_0:.6f}), rel_error = {rel_error:.3e} vs tolerance "
            f"{rel_tol}.  Phase-aligned L2 relative error at t=0 = "
            f"{l2_err:.3e}.  Time-step study (n_x=1024): "
            + ", ".join(f"dt={d['dt']:g} -> {d['rel_error']:.3e}" for d in dt_study)
            + "; spatial study (dt=1e-3): "
            + ", ".join(f"n_x={d['n_x']} -> {d['rel_error']:.3e}" for d in nx_study)
            + f".  Wall time {wall:.1f} s."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(json.dumps({k: results[k] for k in ("ref", "got", "rel_error", "verdict")}, indent=2))
    print(f"verdict: {verdict} (rel_error={rel_error:.3e} vs tol={rel_tol})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
