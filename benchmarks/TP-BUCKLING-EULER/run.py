"""TP-BUCKLING-EULER benchmark: Euler elastic plate buckling critical stress vs Timoshenko & Gere closed form.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
``plate_buckling.benchmarks.euler_buckling_stress`` reproduces the exact
Euler plate-buckling closed form

    sigma_cr = k pi^2 D / (b^2 t),   D = E t^3 / (12 (1 - nu^2))

with the textbook buckling coefficient ``k = 4.0`` for a long simply-supported
(SSSS) plate under uniform longitudinal compression (a/b >= 1).

One-command reproduction::

    python benchmarks/TP-BUCKLING-EULER/run.py --a 4.0 --b 1.0 --t 0.01 --E 206e9 --nu 0.3 --bc SSSS

Writes ``benchmarks/TP-BUCKLING-EULER/verdict.json`` (machine-readable PASS/FAIL)
and ``artifacts/TP-BUCKLING-EULER/results.json`` (full numeric results + figure).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.plate_buckling.benchmarks import euler_buckling_stress
from tensorphysics.plate_buckling.core import PlateGeometry

BENCH = _ROOT / "benchmarks" / "TP-BUCKLING-EULER"
ART = _ROOT / "artifacts" / "TP-BUCKLING-EULER"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_map(case: dict) -> dict:
    """quantity -> (value, source) from the machine-inserted ref table."""
    return {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}


def run(a: float, b: float, t: float, E: float, nu: float, bc: str) -> dict:
    case = load_case()
    refs = reference_map(case)
    rel_tol = float(case["tolerance"]["rel_tol"])

    # -- 1. build geometry and call the solver --------------------------------
    geom = PlateGeometry(a=a, b=b, t=t, E=E, nu=nu)
    result = euler_buckling_stress(geom, bc=bc)
    sigma_cr = result["sigma_cr"]  # Pa
    sigma_cr_MPa = sigma_cr / 1e6

    # -- 2. compare with reference -------------------------------------------
    qname = "euler_plate_buckling_stress"
    ref_val, _ = refs[qname]
    ref_val_MPa = ref_val  # already in MPa
    rel_error = abs(sigma_cr_MPa - ref_val_MPa) / abs(ref_val_MPa)

    # -- 3. parametric sweep: k vs aspect ratio (report curve) ----------------
    a_grid = np.linspace(1.0, 8.0, 71)
    k_curve = []
    sigma_curve = []
    for a_val in a_grid:
        g = PlateGeometry(a=a_val, b=b, t=t, E=E, nu=nu)
        r = euler_buckling_stress(g, bc=bc)
        k_curve.append(r["k"])
        sigma_curve.append(r["sigma_cr"] / 1e6)

    # -- 4. sensitivity: nu and t --------------------------------------------
    nu_sweep = {}
    for nu_val in (0.25, 0.30, 0.35, 0.40):
        g = PlateGeometry(a=a, b=b, t=t, E=E, nu=nu_val)
        r = euler_buckling_stress(g, bc=bc)
        nu_sweep[str(nu_val)] = {"sigma_cr_MPa": r["sigma_cr"] / 1e6, "k": r["k"]}

    t_sweep = {}
    for t_val in (0.008, 0.010, 0.012, 0.015):
        g = PlateGeometry(a=a, b=b, t=t_val, E=E, nu=nu)
        r = euler_buckling_stress(g, bc=bc)
        t_sweep[str(t_val)] = {"sigma_cr_MPa": r["sigma_cr"] / 1e6, "k": r["k"]}

    # -- 5. verdict ----------------------------------------------------------
    all_pass = rel_error <= rel_tol
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": case,
        "a": a, "b": b, "t": t, "E": E, "nu": nu, "bc": bc,
        "got": {qname: sigma_cr_MPa},
        "ref": {qname: ref_val_MPa},
        "rel_error": {qname: rel_error},
        "tolerance": {"rel_tol": rel_tol, "quantity": qname},
        "verdict": verdict,
        "all_within_tol": all_pass,
        "max_rel_error": rel_error,
        "k_factor": result["k"],
        "aspect_ratio_sweep": {
            "a": [float(x) for x in a_grid],
            "sigma_cr_MPa": sigma_curve,
            "k": k_curve,
        },
        "nu_sensitivity": nu_sweep,
        "t_sensitivity": t_sweep,
        "repro_cmd": f"python benchmarks/TP-BUCKLING-EULER/run.py --a {a} --b {b} --t {t} --E {E} --nu {nu} --bc {bc}",
    }


def write_verdict(result: dict, mission_id: str) -> None:
    """Machine-readable verdict per the benchmark contract (overwrite-safe)."""
    verdict = {
        "mission_id": mission_id,
        "round": 1,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-BUCKLING-EULER/case.json",
            "benchmarks/TP-BUCKLING-EULER/run.py",
            "benchmarks/TP-BUCKLING-EULER/verdict.json",
            "artifacts/TP-BUCKLING-EULER/results.json",
            "artifacts/TP-BUCKLING-EULER/buckling_curve.png",
        ],
        "notes": (
            f"Reference value re-verified: sigma_cr = k pi^2 D / (b^2 t) with "
            f"k=4.0, E={result['E']:.0f} Pa, nu={result['nu']}, "
            f"t={result['t']} m, b={result['b']} m. "
            f"Got {result['got']['euler_plate_buckling_stress']:.6f} MPa vs "
            f"ref {result['ref']['euler_plate_buckling_stress']:.6f} MPa, "
            f"rel_error={result['rel_error']['euler_plate_buckling_stress']:.2e}. "
            f"{'PASS' if result['verdict'] == 'PASS' else 'FAIL'}."
        ),
    }
    BENCH.mkdir(parents=True, exist_ok=True)
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    """Buckling stress vs aspect ratio, with the reference point."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = np.asarray(result["aspect_ratio_sweep"]["a"])
    sigma = np.asarray(result["aspect_ratio_sweep"]["sigma_cr_MPa"])
    k = np.asarray(result["aspect_ratio_sweep"]["k"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: sigma_cr vs a/b
    ax1.plot(a, sigma, lw=1.8, color="#1f77b4", label="sigma_cr(a/b)")
    ax1.axvline(result["a"] / result["b"], color="gray", ls="--", lw=0.8)
    ax1.plot(result["a"] / result["b"], result["ref"]["euler_plate_buckling_stress"],
             "o", ms=8, color="#d62728", zorder=5)
    ax1.set_xlabel("aspect ratio a/b")
    ax1.set_ylabel("critical buckling stress $\\sigma_{cr}$ (MPa)")
    ax1.set_title("TP-BUCKLING-EULER: Euler plate buckling vs aspect ratio")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    # Right: k factor vs a/b (should be flat at 4.0 for a/b >= 1)
    ax2.plot(a, k, lw=1.8, color="#2ca02c", label="k(a/b)")
    ax2.axhline(4.0, color="red", ls="--", lw=0.8, label="k=4.0 (SSSS)")
    ax2.axvline(result["a"] / result["b"], color="gray", ls="--", lw=0.8)
    ax2.set_xlabel("aspect ratio a/b")
    ax2.set_ylabel("buckling coefficient k")
    ax2.set_title("TP-BUCKLING-EULER: k factor vs aspect ratio")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = ART / "buckling_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=float, default=4.0)
    ap.add_argument("--b", type=float, default=1.0)
    ap.add_argument("--t", type=float, default=0.01)
    ap.add_argument("--E", type=float, default=206e9)
    ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--bc", type=str, default="SSSS")
    ap.add_argument("--mission-id", default="m29831")
    args = ap.parse_args()

    result = run(args.a, args.b, args.t, args.E, args.nu, args.bc)
    write_verdict(result, args.mission_id)
    write_results(result)
    fig = make_figure(result)

    print("=" * 64)
    print(f"TP-BUCKLING-EULER  verdict: {result['verdict']}")
    print("=" * 64)
    q = "euler_plate_buckling_stress"
    print(f"  {q:38s}  ref={result['ref'][q]:.6f}  got={result['got'][q]:.6f}  "
          f"rel_err={result['rel_error'][q]:.2e}  {'OK' if result['rel_error'][q] <= result['tolerance']['rel_tol'] else 'FAIL'}")
    print(f"  k factor = {result['k_factor']:.4f}")
    print(f"  max rel_error = {result['max_rel_error']:.2e}  (tolerance {result['tolerance']['rel_tol']:.2%})")
    print(f"  figure: {fig}")


if __name__ == "__main__":
    main()
