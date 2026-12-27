#!/usr/bin/env python3
"""TP-PLATE-CLAMPED-SQUARE -- clamped square plate, FEM vs Timoshenko closed form.

The solver is the repository's existing conforming ``C^1`` bicubic-Hermite
(Bogner-Fox-Schmit) Kirchhoff plate element
(:class:`tensorphysics.plate_shell.plate_fe.SSSSPlateFE`).  Only the
constraint set is swapped, by the benchmark-local subclass
:class:`ClampedSquarePlateFE`, which constrains all four nodal dofs
(``w``, ``theta_x``, ``theta_y``, ``w_xy``) on every boundary node -- exactly
the clamped condition ``w = dw/dn = 0`` for a ``C^1`` element.

Usage (one command reproduces results.json + verdict.json)::

    python benchmarks/TP-PLATE-CLAMPED-SQUARE/run.py \
        --a 1.0 --q 1000.0 --E 210e9 --nu 0.3 --h 0.01 --nx 20 --ny 20

Add ``--nx-list 8 16 20 32 40`` for the mesh-refinement study (default) and
``--skip-audit`` to skip the independent reference audit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(BENCH_DIR))

from tensorphysics.plate_shell.navier import (  # noqa: E402
    NAVIER_ALPHA_SQUARE_PUBLISHED,
    navier_plate_center,
)
from tensorphysics.plate_shell.plate_fe import (  # noqa: E402
    SSSSPlateFE,
    element_stiffness,
)

import audit_independent_ref as audit  # noqa: E402

RESULTS_FILE = BENCH_DIR / "results.json"
VERDICT_FILE = BENCH_DIR / "verdict.json"
REF_AUDIT_FILE = BENCH_DIR / "ref_audit.json"

MISSION_ID = 35575
ROUND = 1
ALPHA_REF = 0.00126          # Timoshenko & Woinowsky-Krieger (1959), clamped square
REL_TOL = 0.03


class ClampedSquarePlateFE(SSSSPlateFE):
    """BFS Kirchhoff plate with fully clamped edges (``w = dw/dn = 0``).

    The parent class only carries the SSSS constraint sets.  On a clamped
    edge ``w = 0`` and ``dw/dn = 0``; differentiating ``w = 0`` along the edge
    kills the tangential slope and differentiating ``dw/dn = 0`` along the
    edge kills the twist, so all four nodal dofs vanish on the boundary.
    """

    def constrained_dofs(self, mode: str = "clamped") -> np.ndarray:
        if mode != "clamped":
            return super().constrained_dofs(mode)
        cons = []
        for j in range(self.ny + 1):
            for i in range(self.nx + 1):
                if i in (0, self.nx) or j in (0, self.ny):
                    n = self.node_id(i, j)
                    cons.extend(4 * n + k for k in range(4))
        return np.array(sorted(set(cons)), dtype=int)


def measure_D_from_element(ex: float, ey: float, D: float, nu: float,
                           kappa: float = 1.0) -> float:
    """Recover the flexural rigidity from the element stiffness (patch test).

    Impose the pure-bending field ``w = kappa x^2 / 2`` (exactly
    representable by the bicubic Hermite element) and read the discrete
    strain energy ``U = 1/2 ue^T Ke ue = 1/2 D kappa^2 ex ey``.
    """
    Ke = element_stiffness(ex, ey, D, nu)
    ue = []
    for x, y in ((0.0, 0.0), (ex, 0.0), (ex, ey), (0.0, ey)):
        ue.extend([0.5 * kappa * x * x, 0.0, -kappa * x, 0.0])
    ue = np.asarray(ue, dtype=float)
    U = 0.5 * float(ue @ Ke @ ue)
    return 2.0 * U / (kappa ** 2 * ex * ey)


def run_mesh(a: float, h: float, E: float, nu: float, q: float,
             nx: int, ny: int) -> dict:
    fe = ClampedSquarePlateFE(a=a, b=a, t=h, E=E, nu=nu, nx=nx, ny=ny)
    t0 = time.time()
    fe.solve(q, bc_mode="clamped")
    elapsed = time.time() - t0
    w_c = fe.center_deflection()
    D = fe.D
    return {
        "nx": nx, "ny": ny, "n_elements": nx * ny, "n_dof": int(fe.ndof),
        "n_constrained_dof": int(len(fe._cache["solve"]["cons"])),
        "w_c_m": float(w_c),
        "alpha": float(w_c * D / (q * a ** 4)),
        "reaction_sum_N": fe.reaction_sum(),
        "total_load_N": float(q * a * a),
        "elapsed_s": elapsed,
        "_w_nodal": fe.w_nodal(),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="TP-PLATE-CLAMPED-SQUARE benchmark")
    p.add_argument("--a", type=float, default=1.0, help="plate side [m]")
    p.add_argument("--q", type=float, default=1000.0, help="uniform pressure [Pa]")
    p.add_argument("--E", type=float, default=210e9, help="Young's modulus [Pa]")
    p.add_argument("--nu", type=float, default=0.3, help="Poisson ratio")
    p.add_argument("--h", type=float, default=0.01, help="thickness [m]")
    p.add_argument("--nx", type=int, default=20, help="gate mesh elements along x")
    p.add_argument("--ny", type=int, default=20, help="gate mesh elements along y")
    p.add_argument("--nx-list", type=int, nargs="*", default=[8, 16, 20, 32, 40],
                   help="convergence study meshes (square)")
    p.add_argument("--alpha-ref", type=float, default=ALPHA_REF)
    p.add_argument("--rel-tol", type=float, default=REL_TOL)
    p.add_argument("--mission-id", type=int, default=MISSION_ID)
    p.add_argument("--skip-audit", action="store_true",
                   help="skip the independent reference audit")
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args()

    a, q, E, nu, h = args.a, args.q, args.E, args.nu, args.h
    D_formula = E * h ** 3 / (12.0 * (1.0 - nu ** 2))
    w_ref_verified = args.alpha_ref * q * a ** 4 / D_formula

    # ---------------------------------------------------------------- audit
    if args.skip_audit:
        ref_audit = json.loads(REF_AUDIT_FILE.read_text()) if REF_AUDIT_FILE.exists() else None
    else:
        ref_audit = audit.run_audit(a, q, E, nu, h, args.alpha_ref, n_modes=16)
        REF_AUDIT_FILE.write_text(json.dumps(ref_audit, indent=2))

    # ------------------------------------------------------------- FEM runs
    meshes = sorted(set(list(args.nx_list) + [args.nx]))
    rows = []
    for nx in meshes:
        r = run_mesh(a, h, E, nu, q, nx, nx)
        rows.append(r)
        print(f"  {nx:3d}x{nx:<3d} w_c = {r['w_c_m']:.10e} m  "
              f"alpha = {r['alpha']:.10f}  R = {r['reaction_sum_N']:.6f} N  "
              f"({r['elapsed_s']:.2f} s)")

    gate = run_mesh(a, h, E, nu, q, args.nx, args.ny)
    D_measured = measure_D_from_element(a / args.nx, a / args.ny, D_formula, nu)

    # ------------------------------------------------------------- control
    # same element / mesh / load, only the constraint set is switched back to
    # the parent's SSSS set -> must reproduce the independent Navier series
    fe_ctrl = ClampedSquarePlateFE(a=a, b=a, t=h, E=E, nu=nu,
                                   nx=args.nx, ny=args.ny)
    fe_ctrl.solve(q, bc_mode="natural")
    w_ctrl = fe_ctrl.center_deflection()
    nav = navier_plate_center(a, a, h, E, nu, q, n_terms=61)
    control = {
        "bc": "SSSS (parent 'natural' constraint set, same element/mesh/load)",
        "w_c_m": w_ctrl,
        "alpha": w_ctrl * D_formula / (q * a ** 4),
        "navier_w_m": nav["w"],
        "navier_alpha": nav["alpha_deflection"],
        "published_alpha": NAVIER_ALPHA_SQUARE_PUBLISHED,
        "rel_error_vs_navier": abs(w_ctrl - nav["w"]) / abs(nav["w"]),
    }

    # ------------------------------------------------------- nu sensitivity
    nu_rows = []
    for nu_i in (0.0, 0.15, 0.3, 0.45):
        r = run_mesh(a, h, E, nu_i, q, args.nx, args.ny)
        nu_rows.append({"nu": nu_i, "D_Nm": E * h ** 3 / (12.0 * (1.0 - nu_i ** 2)),
                        "w_c_m": r["w_c_m"], "alpha": r["alpha"]})

    # ------------------------------------------------------------- errors
    def rel(got, ref):
        return float(abs(got - ref) / abs(ref))

    design_w_ref = json.loads((BENCH_DIR / "case.json").read_text())["ref"][0]["value"]
    alpha_conv = (ref_audit["route2_finite_difference"]["alpha_richardson"]
                  if ref_audit else None)
    alpha_ritz = (ref_audit["route3_ritz_beam_eigenfunctions"]["alpha"]
                  if ref_audit else None)
    w_conv = alpha_conv * q * a ** 4 / D_formula if alpha_conv else None

    rel_err = {
        "center_deflection_w_max_vs_verified_closed_form": rel(gate["w_c_m"], w_ref_verified),
        "center_deflection_w_max_vs_design_sheet_value": rel(gate["w_c_m"], design_w_ref),
        "flexural_rigidity_D": rel(D_measured, D_formula),
    }
    if w_conv:
        rel_err["center_deflection_w_max_vs_independent_converged"] = rel(gate["w_c_m"], w_conv)

    passed = all(v <= args.rel_tol for v in rel_err.values())
    verdict = "PASS" if passed else "FAIL"

    # convergence of the centre deflection against the independent FD-Richardson
    # value; only meshes whose error is above the reference's own accuracy
    # floor (3e-9) are used for the log-log fit
    err_rows = []
    order = None
    order_meshes = []
    if alpha_conv:
        err_rows = [{"nx": r["nx"],
                     "abs_err_vs_fd_richardson": abs(r["alpha"] - alpha_conv)}
                    for r in rows]
        usable = [(e["nx"], e["abs_err_vs_fd_richardson"]) for e in err_rows
                  if e["abs_err_vs_fd_richardson"] > 3e-9]
        if len(usable) >= 2:
            ns = np.array([n for n, _ in usable], dtype=float)
            es = np.array([e for _, e in usable], dtype=float)
            order = float(-np.polyfit(np.log(ns), np.log(es), 1)[0])
            order_meshes = [int(n) for n in ns]
    deltas = [{"from": rows[i - 1]["nx"], "to": rows[i]["nx"],
               "alpha_delta": rows[i]["alpha"] - rows[i - 1]["alpha"]}
              for i in range(1, len(rows))]
    rel_fd_ritz = (abs(alpha_conv - alpha_ritz) / alpha_conv
                   if (alpha_conv and alpha_ritz) else None)

    results = {
        "benchmark": "TP-PLATE-CLAMPED-SQUARE",
        "mission_id": args.mission_id,
        "params": {"a_m": a, "h_m": h, "E_Pa": E, "nu": nu, "q_Pa": q,
                   "bc": "clamped (w = dw/dn = 0 on all four edges)"},
        "element": "BFS bicubic Hermite C1 Kirchhoff plate (16 dof)",
        "D_formula_Nm": D_formula,
        "D_measured_element_patch_Nm": D_measured,
        "reference": {
            "alpha_ref": args.alpha_ref,
            "w_max_closed_form_m": w_ref_verified,
            "w_max_design_sheet_m": design_w_ref,
            "alpha_independent_converged": alpha_conv,
            "alpha_ritz": alpha_ritz,
            "w_max_independent_converged_m": w_conv,
        },
        "gate_mesh": {k: v for k, v in gate.items() if not k.startswith("_")},
        "meshes": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "control_ssss_same_element": control,
        "nu_sensitivity": nu_rows,
        "rel_error": rel_err,
        "tolerance": {"rel_tol": args.rel_tol, "quantity": "center deflection w_max"},
        "convergence": {
            "observed_order_vs_fd_richardson": order,
            "order_fit_meshes": order_meshes,
            "order_fit_floor": 3e-9,
            "abs_err_vs_fd_richardson": err_rows,
            "successive_alpha_deltas": deltas,
            "bracketing": ("conforming FEM and Ritz converge from below, the FD "
                           "stencil from above -> the exact alpha is bracketed"),
            "rel_diff_fd_richardson_vs_ritz": rel_fd_ritz,
        },
        "verdict": verdict,
        "w_fem_gate": gate["_w_nodal"].tolist(),
    }
    if ref_audit is not None:
        # independent Ritz field on the gate mesh grid (for the figures)
        ritz = audit.ritz_clamped_square(a, q, D_formula, n_modes=16)
        xi = np.linspace(0.0, 1.0, args.nx + 1)
        results["w_ritz_gate"] = audit.ritz_field(ritz, xi, xi).tolist()

    notes = (
        f"ref re-check: the design sheet quotes w_max = {design_w_ref!r} m, but its own "
        f"formula (alpha = {args.alpha_ref}, D = E h^3 / (12 (1 - nu^2)) = {D_formula!r} N m) "
        f"evaluates to {w_ref_verified!r} m; the design value is 0.0042 % low (arithmetic slip "
        f"in the design sheet, it corresponds to alpha = 0.00125994). The verified closed form "
        f"is used as the gate reference, the design-sheet value is kept as a second anchor. "
        f"Two independent routes (13-point biharmonic FD with Richardson extrapolation: "
        f"alpha = {alpha_conv!r}; Ritz on clamped-clamped beam eigenfunctions, 16 modes: "
        f"alpha = {alpha_ritz!r}) agree with each other to {rel_fd_ritz:.2e} relative and sit "
        f"{100.0 * (alpha_conv - args.alpha_ref) / args.alpha_ref:.2f} % above the "
        f"3-significant-digit literature coefficient 0.00126, i.e. the literature value is "
        f"correct to its stated precision. "
        f"Deviation from spec: the repo has no Mindlin quad8 plate element with clamped BCs, "
        f"so the gate uses the existing conforming Kirchhoff-Love BFS rectangle at the "
        f"prescribed 20x20 (gate) and 40x40 (convergence) densities; h/a = 0.01 is a thin "
        f"plate, where Kirchhoff theory is the appropriate model. "
        f"Control: the same element/mesh/load with the parent SSSS constraint set gives "
        f"alpha = {control['alpha']!r} vs the independent Navier series "
        f"{control['navier_alpha']!r} (rel err {control['rel_error_vs_navier']:.2e}), so the "
        f"only changed variable against the clamped run is the constraint set. "
        f"w_max at the gate mesh = {gate['w_c_m']!r} m; D measured by an element pure-bending "
        f"patch test = {D_measured!r} N m; vertical reaction sum = {gate['reaction_sum_N']!r} N "
        f"vs applied load {gate['total_load_N']!r} N."
    )

    verdict_payload = {
        "mission_id": args.mission_id,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "center_deflection_w_max": w_ref_verified,
            "flexural_rigidity_D": D_formula,
            "source": "Timoshenko & Woinowsky-Krieger (1959) Theory of Plates and Shells, "
                      "clamped square plate under uniform load: w_max = 0.00126 q a^4 / D, "
                      "D = E h^3 / (12 (1 - nu^2))",
            "design_sheet_value_center_deflection_w_max": design_w_ref,
            "independent_converged_alpha": alpha_conv,
            "independent_ritz_alpha": alpha_ritz,
        },
        "got": {
            "center_deflection_w_max": gate["w_c_m"],
            "flexural_rigidity_D": D_measured,
            "alpha": gate["alpha"],
            "gate_mesh": f"{args.nx}x{args.ny}",
        },
        "rel_error": rel_err,
        "tolerance": {"rel_tol": args.rel_tol, "quantity": "center deflection w_max"},
        "repro_cmd": (f"python benchmarks/TP-PLATE-CLAMPED-SQUARE/run.py --a {a:g} "
                      f"--q {q:g} --E {E:g} --nu {nu:g} --h {h:g} "
                      f"--nx {args.nx} --ny {args.ny}"),
        "artifacts": [
            "benchmarks/TP-PLATE-CLAMPED-SQUARE/case.json",
            "benchmarks/TP-PLATE-CLAMPED-SQUARE/run.py",
            "benchmarks/TP-PLATE-CLAMPED-SQUARE/audit_independent_ref.py",
            "benchmarks/TP-PLATE-CLAMPED-SQUARE/results.json",
            "benchmarks/TP-PLATE-CLAMPED-SQUARE/ref_audit.json",
            "benchmarks/TP-PLATE-CLAMPED-SQUARE/verdict.json",
            "benchmarks/TP-PLATE-CLAMPED-SQUARE/figures",
        ],
        "notes": notes,
    }

    if not args.no_write:
        RESULTS_FILE.write_text(json.dumps(results, indent=2))
        VERDICT_FILE.write_text(json.dumps(verdict_payload, indent=2))

    print()
    print(f"ref (verified closed form) w_max = {w_ref_verified:.10e} m")
    print(f"ref (design sheet)        w_max = {design_w_ref:.10e} m")
    print(f"got (FEM {args.nx}x{args.ny})          w_max = {gate['w_c_m']:.10e} m")
    for k, v in rel_err.items():
        print(f"  rel_error {k} = {100.0 * v:.4f} %  [{'OK' if v <= args.rel_tol else 'FAIL'}]")
    print(f"control SSSS alpha = {control['alpha']:.10f} vs Navier "
          f"{control['navier_alpha']:.10f} (rel err {control['rel_error_vs_navier']:.2e})")
    print(f"D formula = {D_formula!r} N m, D measured (patch test) = {D_measured!r} N m")
    print(f"observed convergence order (vs FD-Richardson) = {order} "
          f"on meshes {order_meshes}")
    print(f"VERDICT: {verdict}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
