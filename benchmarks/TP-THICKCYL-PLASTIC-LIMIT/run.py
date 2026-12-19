"""TP-THICKCYL-PLASTIC-LIMIT benchmark: incremental J2 FE plastic collapse pressure
of a plane-strain thick-walled cylinder vs the exact limit pressure.

Benchmark R1 (owner 2026-12-02 benchmark line).  A plane-strain
elastic-perfectly-plastic (J2, von Mises, sigma_y0 = 250 MPa) thick-walled
cylinder (a = 1 m, b = 2 m, E = 210 GPa, nu = 0.3) is pressurised incrementally
(30 load increments up to 1.15 x p_L) with the TensorPhysics incremental
Newton-Raphson J2 FE solver (Hex8, b-bar formulation, 4 radial x 8 circumferential
elements on a quarter model).  The FE collapse pressure is the pressure at which
the plastic front first reaches the outer wall (plastic zone traverses the whole
wall), which must equal the exact elastic-perfectly-plastic limit pressure

    p_L = (2 sigma_y / sqrt(3)) ln(b/a)

(Hill 1950, *The Mathematical Theory of Plasticity*, Ch. 5; Chakrabarty 1987,
*Theory of Plasticity*).  The reference value is recomputed independently inside
this script from the closed form (not from the module under test).

Implementation under test:
``tensorphysics.solid_fem.verification.cylinder_limit_pressure`` (incremental
Newton-Raphson with radial-return J2 constitutive integration, b-bar
formulation, quarter-model symmetry BCs).

One-command reproduction::

    python benchmarks/TP-THICKCYL-PLASTIC-LIMIT/run.py --a 1.0 --b 2.0 --sigma-y 250e6 --n-radial 4 --n-circ 8 --n-steps 30

Writes ``benchmarks/TP-THICKCYL-PLASTIC-LIMIT/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-THICKCYL-PLASTIC-LIMIT/results.json`` +
``artifacts/TP-THICKCYL-PLASTIC-LIMIT/load_curve.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package over any installed copy
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.solid_fem.verification import cylinder_limit_pressure

BENCH = _ROOT / "benchmarks" / "TP-THICKCYL-PLASTIC-LIMIT"
ART = _ROOT / "artifacts" / "TP-THICKCYL-PLASTIC-LIMIT"
MISSION_ID = "m33341"
ROUND = 1


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def closed_form_limit_pressure(a: float, b: float, sigma_y: float) -> float:
    """Independent recomputation of p_L = (2 sigma_y / sqrt(3)) ln(b/a)."""
    return (2.0 * sigma_y / math.sqrt(3.0)) * math.log(b / a)


def make_figure(curve: list[dict], p_ref: float, p_fe: float | None,
                out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = [c["pressure"] / 1e6 for c in curve]
    a_out = [c["alpha_outer"] for c in curve]
    a_max = [c["alpha_max"] for c in curve]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(p, a_out, "o-", ms=3, label="outer wall (plastic front arrival)")
    ax1.plot(p, a_max, "s-", ms=3, label="max in wall")
    ax1.axvline(p_ref / 1e6, color="r", ls="--", lw=1.2,
                label=f"exact p_L = {p_ref / 1e6:.2f} MPa")
    if p_fe is not None:
        ax1.axvline(p_fe / 1e6, color="g", ls=":", lw=1.5,
                    label=f"FE p_traverse = {p_fe / 1e6:.2f} MPa")
    ax1.set_xlabel("internal pressure (MPa)")
    ax1.set_ylabel("plastic multiplier alpha")
    ax1.set_title("Plastic front traversal (quarter model, 4x8 Hex8)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    p_over = [c["pressure_over_p_limit"] for c in curve]
    ur = [c["ur_inner"] * 1e3 for c in curve]
    ax2.plot(p_over, ur, "o-", ms=3)
    ax2.axvline(1.0, color="r", ls="--", lw=1.2, label="p = p_L (exact)")
    ax2.set_xlabel("p / p_L")
    ax2.set_ylabel("inner-wall radial displacement u_r (mm)")
    ax2.set_title("Load curve: inner displacement vs normalised pressure")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=float, default=1.0, help="inner radius (m)")
    ap.add_argument("--b", type=float, default=2.0, help="outer radius (m)")
    ap.add_argument("--sigma-y", type=float, default=250e6, help="yield stress (Pa)")
    ap.add_argument("--E", type=float, default=210e9, help="Young's modulus (Pa)")
    ap.add_argument("--nu", type=float, default=0.3, help="Poisson ratio")
    ap.add_argument("--n-radial", type=int, default=4)
    ap.add_argument("--n-circ", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=30)
    ap.add_argument("--hardening", type=float, default=0.0)
    ap.add_argument("--formulation", default="bbar")
    ap.add_argument("--p-max-factor", type=float, default=1.15)
    args = ap.parse_args()

    case = load_case()
    tol = float(case["tolerance"]["rel_tol"])
    ref_spec = float(case["ref"][0]["value"])

    # independent reference (closed form, recomputed here, not from the module)
    p_ref = closed_form_limit_pressure(args.a, args.b, args.sigma_y)
    ref_check = abs(p_ref - ref_spec) / abs(ref_spec)

    t0 = time.time()
    res = cylinder_limit_pressure(
        a=args.a, b=args.b, E=args.E, nu=args.nu,
        sigma_y0=args.sigma_y, hardening=args.hardening,
        n_radial=args.n_radial, n_circ=args.n_circ, n_steps=args.n_steps,
        p_max_factor=args.p_max_factor, element="hex8",
        formulation=args.formulation,
    )
    wall_s = time.time() - t0

    p_fe = res["p_limit_fe"]
    rel_err = None if p_fe is None else abs(p_fe - p_ref) / abs(p_ref)
    verdict = "PASS" if (p_fe is not None and rel_err is not None and rel_err <= tol) else "FAIL"

    ART.mkdir(parents=True, exist_ok=True)
    png = ART / "load_curve.png"
    make_figure(res["load_curve"], p_ref, p_fe, png)

    results = {
        "case": case["code"],
        "params": {
            "a_m": args.a, "b_m": args.b, "E_Pa": args.E, "nu": args.nu,
            "sigma_y0_Pa": args.sigma_y, "hardening": args.hardening,
            "n_radial": args.n_radial, "n_circ": args.n_circ,
            "n_steps": args.n_steps, "element": "hex8",
            "formulation": args.formulation, "p_max_factor": args.p_max_factor,
        },
        "ref": {
            "limit_pressure_Pa": p_ref,
            "spec_value_Pa": ref_spec,
            "spec_recheck_rel_error": ref_check,
            "source": case["ref"][0]["source"],
        },
        "got": {
            "limit_pressure_Pa": None if p_fe is None else float(p_fe),
            "p_limit_analytic_module_Pa": float(res["p_limit_analytic"]),
            "last_converged_pressure_Pa": float(res["last_converged_pressure"]),
        },
        "rel_error": {"limit_pressure": None if rel_err is None else float(rel_err)},
        "tolerance": {"rel_tol": tol, "quantity": "limit_pressure"},
        "verdict": verdict,
        "wall_time_s": wall_s,
        "load_curve": res["load_curve"],
        "residual_traces": res["residual_traces"],
    }
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {"limit_pressure": p_ref},
        "got": {"limit_pressure": None if p_fe is None else float(p_fe)},
        "rel_error": {"limit_pressure": None if rel_err is None else float(rel_err)},
        "tolerance": {"rel_tol": tol, "quantity": "limit_pressure"},
        "repro_cmd": (
            f"python benchmarks/TP-THICKCYL-PLASTIC-LIMIT/run.py --a {args.a} "
            f"--b {args.b} --sigma-y {args.sigma_y:.6g} --n-radial {args.n_radial} "
            f"--n-circ {args.n_circ} --n-steps {args.n_steps}"
        ),
        "artifacts": [
            "benchmarks/TP-THICKCYL-PLASTIC-LIMIT/case.json",
            "benchmarks/TP-THICKCYL-PLASTIC-LIMIT/run.py",
            "benchmarks/TP-THICKCYL-PLASTIC-LIMIT/verdict.json",
            "artifacts/TP-THICKCYL-PLASTIC-LIMIT/results.json",
            "artifacts/TP-THICKCYL-PLASTIC-LIMIT/load_curve.png",
        ],
        "notes": (
            f"Reference p_L = (2*sigma_y/sqrt(3))*ln(b/a) recomputed independently "
            f"in run.py: {p_ref:.6f} Pa vs spec {ref_spec:.6f} Pa "
            f"(recheck rel_error {ref_check:.2e}). FE collapse pressure (plastic "
            f"front first reaching the outer wall, 4x8 Hex8 b-bar quarter model, "
            f"{args.n_steps} increments): {p_fe if p_fe is None else format(p_fe, '.6f')} Pa, "
            f"rel_error {rel_err if rel_err is None else format(rel_err, '.4f')} vs "
            f"tolerance {tol}. Wall time {wall_s:.1f} s."
        ),
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict_doc, fh, indent=2)

    print(json.dumps({
        "verdict": verdict,
        "ref_Pa": p_ref,
        "got_Pa": p_fe,
        "rel_error": rel_err,
        "tolerance": tol,
        "wall_time_s": wall_s,
    }, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
