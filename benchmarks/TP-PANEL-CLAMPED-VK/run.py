#!/usr/bin/env python3
"""Benchmark runner for TP-PANEL-CLAMPED-VK.

Linear small-load limit of the von Karman elastoplastic Ritz panel solver
(:class:`tensorphysics.grounding_damage.panel.VonKarmanPanel`) for a fully
clamped square plate under uniform pressure, compared with the classical
Timoshenko & Woinowsky-Krieger (1959) Table 35 coefficient

    w_max = 1.26e-3 q a^4 / D,   D = E t^3 / (12 (1 - nu^2)).

One-command reproduction::

    python benchmarks/TP-PANEL-CLAMPED-VK/run.py --a 1.0 --b 1.0 --t 0.02 \
        --q 1e4 --bc clamped --n-x 21 --n-y 21

Writes ``benchmarks/TP-PANEL-CLAMPED-VK/verdict.json`` (machine-readable
PASS/FAIL), ``artifacts/TP-PANEL-CLAMPED-VK/results.json`` (full numbers,
grid convergence and load-linearity checks) and a figure in the same dir.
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

from tensorphysics.grounding_damage.material import SteelGrade
from tensorphysics.grounding_damage.panel import PanelSpec, VonKarmanPanel

BENCH = _ROOT / "benchmarks" / "TP-PANEL-CLAMPED-VK"
ART = _ROOT / "artifacts" / "TP-PANEL-CLAMPED-VK"
CODE = "TP-PANEL-CLAMPED-VK"
MISSION_ID = 33711


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def make_solver(a: float, b: float, t: float, E: float, nu: float, bc: str,
                n_x: int, n_y: int, w_modes: int, uv_modes: int,
                n_layers: int, load_steps: int = 3) -> VonKarmanPanel:
    grade = SteelGrade("NV-FH36", E=E, nu=nu)
    spec = PanelSpec(a=a, b=b, t=t, grade=grade, bc=bc, n_x=n_x, n_y=n_y,
                     n_layers=n_layers, w_modes=w_modes, uv_modes=uv_modes)
    return VonKarmanPanel(spec, load_steps=load_steps)


def solve_center(solver: VonKarmanPanel, q: float, load_steps: int = 3) -> dict:
    resp = solver.pressure_deflection(q, load_steps=load_steps)
    w = float(resp.deflection[-1])
    return {
        "w_center": w,
        "sigma_vm_max": float(resp.sigma_vm_max[-1]),
        "eps_pl_max": float(resp.eps_pl_max[-1]),
        "elastic": bool(float(resp.eps_pl_max[-1]) == 0.0),
        "mode_shape": resp.mode_shape,
        "x": resp.coords[0],
        "y": resp.coords[1],
        "pressure": resp.pressure,
        "deflection_path": resp.deflection,
    }


def write_figure(path: Path, sol: dict, a: float, b: float) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - figure is optional
        return
    x, y = sol["x"], sol["y"]
    w = sol["mode_shape"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    cf = ax.contourf(x, y, w * 1e3, levels=20, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="w(x, y) [mm]")
    ax.set_title("Central deflection field (clamped, q=10 kPa)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")

    ax = axes[1]
    # centreline profile vs parabolic/classical shape is qualitative; plot load path
    ax.plot(sol["pressure"] / 1e3, sol["deflection_path"] * 1e3, "o-",
            label="von Karman Ritz (last steps)")
    ax.set_xlabel("pressure q [kPa]")
    ax.set_ylabel("w_center [mm]")
    ax.set_title("Load-deflection (small-load linear regime)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    case = load_case()
    p = case["params"]

    ap = argparse.ArgumentParser(description="TP-PANEL-CLAMPED-VK benchmark runner")
    ap.add_argument("--a", type=float, default=p["a_m"])
    ap.add_argument("--b", type=float, default=p["b_m"])
    ap.add_argument("--t", type=float, default=p["t_m"])
    ap.add_argument("--E", type=float, default=p["E_Pa"])
    ap.add_argument("--nu", type=float, default=p["nu"])
    ap.add_argument("--q", type=float, default=p["q_Pa"])
    ap.add_argument("--bc", default=p["bc"])
    ap.add_argument("--n-x", type=int, default=p["n_x"])
    ap.add_argument("--n-y", type=int, default=p["n_y"])
    ap.add_argument("--w-modes", type=int, default=p["w_modes"])
    ap.add_argument("--uv-modes", type=int, default=p["uv_modes"])
    ap.add_argument("--n-layers", type=int, default=p["n_layers"])
    ap.add_argument("--mission-id", type=int, default=MISSION_ID)
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()

    # ---- reference: Timoshenko & Woinowsky-Krieger Table 35 alpha = 0.00126
    D = args.E * args.t**3 / (12.0 * (1.0 - args.nu**2))
    alpha_ref = float(case["ref"][0]["value"])
    w_ref = float(case["ref"][1]["value"])
    w_ref_from_alpha = alpha_ref * args.q * args.a**4 / D
    # re-evaluate ref with the run parameters (must match the inserted value)
    if abs(w_ref_from_alpha - w_ref) / w_ref > 1e-9:
        w_ref_use = w_ref_from_alpha
        ref_note = ("case.json ref w_max differs from alpha*q*a^4/D at the supplied "
                    f"params ({w_ref:.6e} -> {w_ref_from_alpha:.6e}); using closed-form value")
    else:
        w_ref_use = w_ref
        ref_note = "ref w_max = alpha q a^4 / D matches case.json exactly"

    tol = float(case["tolerance"]["rel_tol"])

    # ---- run the solver at the case parameters
    t0 = time.time()
    solver = make_solver(args.a, args.b, args.t, args.E, args.nu, args.bc,
                         args.n_x, args.n_y, args.w_modes, args.uv_modes,
                         args.n_layers)
    sol = solve_center(solver, args.q)
    elapsed = time.time() - t0
    got = sol["w_center"]
    rel_err = abs(got - w_ref_use) / abs(w_ref_use)

    # ---- convergence / sensitivity studies (two extra points each)
    conv = {}
    for label, n, wm in (("mesh_41_modes_3", 41, args.w_modes),
                         ("mesh_21_modes_5", args.n_x, 5)):
        s2 = make_solver(args.a, args.b, args.t, args.E, args.nu, args.bc,
                         n, n if n != args.n_x else args.n_y, wm,
                         args.uv_modes, args.n_layers)
        r2 = solve_center(s2, args.q)
        conv[label] = {
            "n_x": n, "n_y": n if n != args.n_x else args.n_y, "w_modes": wm,
            "w_center": r2["w_center"],
            "rel_error_vs_ref": abs(r2["w_center"] - w_ref_use) / abs(w_ref_use),
        }
    # load linearity: at q/10 should be exactly 1/10 of w (linear small-load limit)
    s_lo = make_solver(args.a, args.b, args.t, args.E, args.nu, args.bc,
                       args.n_x, args.n_y, args.w_modes, args.uv_modes,
                       args.n_layers)
    r_lo = solve_center(s_lo, args.q / 10.0)
    linearity_ratio = r_lo["w_center"] / got

    passed = bool(rel_err <= tol)

    ART.mkdir(parents=True, exist_ok=True)
    fig_path = ART / "clamped_panel_field.png"
    write_figure(fig_path, sol, args.a, args.b)

    results = {
        "mission_id": args.mission_id,
        "benchmark_code": CODE,
        "params": {
            "a_m": args.a, "b_m": args.b, "t_m": args.t, "E_Pa": args.E,
            "nu": args.nu, "q_Pa": args.q, "bc": args.bc,
            "n_x": args.n_x, "n_y": args.n_y, "w_modes": args.w_modes,
            "uv_modes": args.uv_modes, "n_layers": args.n_layers,
        },
        "derived": {
            "D_Nm": D,
            "sigma_vm_max_Pa": sol["sigma_vm_max"],
            "eps_pl_max": sol["eps_pl_max"],
            "elastic_small_load_limit": sol["elastic"],
            "elapsed_s": elapsed,
        },
        "reference": {
            "alpha": alpha_ref,
            "w_max_m": w_ref_use,
            "note": ref_note,
        },
        "got": {"central_deflection_w_max_m": got},
        "comparison": {
            "rel_error": rel_err,
            "tolerance": tol,
            "pass": passed,
        },
        "convergence": conv,
        "sensitivity": {
            "linearity_w(q/10)/w(q)": linearity_ratio,
            "linearity_ideal": 0.1,
        },
    }
    results_path = ART / "results.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    verdict = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "central_deflection_coefficient": alpha_ref,
            "central_deflection_w_max": w_ref_use,
        },
        "got": {"central_deflection_w_max": got},
        "rel_error": {"central_deflection_w_max": rel_err},
        "tolerance": {"rel_tol": tol, "quantity": case["tolerance"]["quantity"]},
        "repro_cmd": (
            "python benchmarks/TP-PANEL-CLAMPED-VK/run.py "
            f"--a {args.a} --b {args.b} --t {args.t} --q {args.q:.0f} "
            f"--bc {args.bc} --n-x {args.n_x} --n-y {args.n_y}"
        ),
        "artifacts": [
            "benchmarks/TP-PANEL-CLAMPED-VK/case.json",
            "benchmarks/TP-PANEL-CLAMPED-VK/run.py",
            "benchmarks/TP-PANEL-CLAMPED-VK/verdict.json",
            "artifacts/TP-PANEL-CLAMPED-VK/results.json",
            "artifacts/TP-PANEL-CLAMPED-VK/clamped_panel_field.png",
        ],
        "notes": (
            f"rel_error={rel_err:.6f} vs tolerance={tol:.4f}; "
            f"D={D:.2f} N m; elastic limit sigma_vm_max={sol['sigma_vm_max']:.3e} Pa "
            f"(eps_pl=0); mesh 41x41 -> {conv['mesh_41_modes_3']['w_center']:.6e} m "
            f"(rel {conv['mesh_41_modes_3']['rel_error_vs_ref']:.4%}), "
            f"w_modes=5 -> {conv['mesh_21_modes_5']['w_center']:.6e} m "
            f"(rel {conv['mesh_21_modes_5']['rel_error_vs_ref']:.4%}); "
            f"linearity w(q/10)/w(q)={linearity_ratio:.6f} (ideal 0.1)."
        ),
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2)

    print(f"{CODE}: got={got:.8e} m  ref={w_ref_use:.8e} m  "
          f"rel_error={rel_err:.6f}  tol={tol:.4f}  -> "
          f"{'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
