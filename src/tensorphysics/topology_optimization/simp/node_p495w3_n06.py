"""Node acceptance driver ``p495w3-n06``: SIMP density filter + sensitivity consistency.

Campaign criteria (all numbers are computed here and written to
``verification.json`` -- zero hand transcription):

===========  ==================================================================
criterion    statement
===========  ==================================================================
(a)          unfiltered p=3 MBB beam (100x50, volfrac 0.5, seeded +/-5 %
             perturbation): Fourier high-frequency peak / fundamental peak
             ``> 5 dB`` (checkerboard present);
(b)          same problem with linear density filter ``r = 1.5`` elements:
             Fourier ratio ``< 0 dB`` (checkerboard removed);
(c)          filtered compliance cost ``|C_filt - C_unfilt| / C_unfilt < 30 %``;
(d)          10x10 grid, random density field (fixed seed, values in
             [0.05, 1] so every element has a non-zero SIMP slope):
             per-element adjoint-vs-central-FD relative error ``< 1e-4``;
(e)          h-refinement 20^2 -> 40^2 -> 80^2 -> 160^2 on a fixed smooth
             design field: compliance convergence order ``>= 1.5`` and
             sensitivity-error (adjoint vs complex-step) convergence order
             ``>= 1.0``;
(f)          pytest green + coverage of the new modules ``>= 80 %``;
(g)          capability ledger rescan: ``fem.simp.density_filter`` and
             ``fem.simp.sensitivity_consistency`` WITHHELD -> REAL (evidence =
             this JSON + the pytest suite; the ledger update itself is a
             platform-side action).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any, Sequence

import numpy as np

from .density_filter import DensityFilter, checkerboard_index
from .fem2d import Q4Mesh
from .filter_acceptance import convergence_order
from .fourier_checkerboard import fourier_report
from .problems import build_mbb_beam, build_cantilever, run_simp
from .sensitivity import (
    adjoint_sensitivity,
    complex_step_sensitivity,
    fd_sensitivity,
)

__all__ = [
    "run_fourier_acceptance",
    "sensitivity_consistency_10x10",
    "h_refinement_study",
    "main",
]

MBB_NELX = 100
MBB_NELY = 50
MBB_VOLFRAC = 0.5
FILTER_RADIUS = 1.5
PERTURB_SEED = 0
PERTURB_AMP = 0.05
SENS_GRID = 10
SENS_SEED = 20261222
SENS_DELTA = 1e-6
SENS_REL_TOL = 1e-4
H_LEVELS = (20, 40, 80, 160)
H_SENS_ELEMENTS = 100
H_SENS_SEED = 7
COMPLIANCE_ORDER_MIN = 1.5
SENS_ORDER_MIN = 1.0


def _seeded_perturbation(n: int, seed: int, amp: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 1.0 + amp * (2.0 * rng.random(n) - 1.0)


def _mbb_run(radius: float | None, *, iters: int = 300) -> dict[str, Any]:
    problem = build_mbb_beam(MBB_NELX, MBB_NELY, MBB_VOLFRAC)
    n = problem.mesh.n_elems
    rho0 = np.full(n, MBB_VOLFRAC) * _seeded_perturbation(n, PERTURB_SEED, PERTURB_AMP)
    res = run_simp(problem, radius=radius, penal=3.0, iters=iters, rho0=rho0)
    rho_phys = np.asarray(res["rho_physical"]).reshape(problem.mesh.shape)
    rep = fourier_report(rho_phys)
    res["fourier"] = rep
    return res


def run_fourier_acceptance(*, iters: int = 300) -> dict[str, Any]:
    """Criteria (a)-(c): MBB beam, unfiltered vs filtered, spectral detector."""
    t0 = time.time()
    unf = _mbb_run(None, iters=iters)
    fil = _mbb_run(FILTER_RADIUS, iters=iters)

    c_unf = float(unf["compliance"])
    c_fil = float(fil["compliance"])
    cost = abs(c_fil - c_unf) / c_unf

    a = unf["fourier"]["ratio_db"]
    b = fil["fourier"]["ratio_db"]
    verdict = {
        "a_unfiltered_checkerboard_gt_5db": bool(a > 5.0),
        "b_filtered_checkerboard_lt_0db": bool(b < 0.0),
        "c_filtered_compliance_cost_lt_30pct": bool(cost < 0.30),
    }
    return {
        "criterion": "fourier_checkerboard",
        "problem": {
            "name": "mbb_beam",
            "nelx": MBB_NELX,
            "nely": MBB_NELY,
            "volfrac": MBB_VOLFRAC,
            "penal": 3.0,
            "filter_radius": FILTER_RADIUS,
            "perturbation": {"seed": PERTURB_SEED, "amplitude": PERTURB_AMP},
            "iters": iters,
        },
        "unfiltered": {
            "compliance": c_unf,
            "iterations": unf["iterations"],
            "converged": unf["converged"],
            "checkerboard_index": unf["checkerboard_index"],
            "fourier": unf["fourier"],
        },
        "filtered": {
            "compliance": c_fil,
            "iterations": fil["iterations"],
            "converged": fil["converged"],
            "checkerboard_index": fil["checkerboard_index"],
            "fourier": fil["fourier"],
        },
        "compliance_cost": cost,
        "verdict": verdict,
        "wall_seconds": time.time() - t0,
    }


def sensitivity_consistency_10x10(
    *,
    seed: int = SENS_SEED,
    delta: float = SENS_DELTA,
    rel_tol: float = SENS_REL_TOL,
) -> dict[str, Any]:
    """Criterion (d): per-element adjoint vs central FD on a 10x10 random field.

    The random field is drawn in ``[0.05, 1.0]`` so that every element has a
    strictly positive SIMP slope and the pointwise relative error is defined on
    all 100 elements (no void exclusion needed).
    """
    n = SENS_GRID * SENS_GRID
    rng = np.random.default_rng(seed)
    rho = 0.05 + 0.95 * rng.random(n)

    problem = build_cantilever(SENS_GRID, SENS_GRID, volfrac=0.5)
    mesh = problem.mesh
    C, _, dc = adjoint_sensitivity(mesh, rho, problem.F, problem.fixed_dofs, penal=3.0)
    if dc is None:
        raise RuntimeError("base design is singular")
    fd = fd_sensitivity(
        mesh, rho, problem.F, problem.fixed_dofs,
        delta=delta, scheme="central", penal=3.0, workers=4,
    )
    fd = np.asarray(fd, dtype=float).ravel()
    dc = np.asarray(dc, dtype=float).ravel()

    scale = float(np.max(np.abs(dc)))
    rel = np.abs(dc - fd) / np.maximum(np.abs(dc), 1e-300)
    active = np.abs(dc) > 1e-6 * scale
    return {
        "criterion": "sensitivity_consistency_10x10",
        "grid": SENS_GRID,
        "seed": seed,
        "delta": delta,
        "compliance": float(C),
        "n_elements": int(n),
        "n_active": int(active.sum()),
        "max_abs_error": float(np.max(np.abs(dc - fd))),
        "l2_rel": float(np.linalg.norm(dc - fd) / np.linalg.norm(dc)),
        "max_rel_error_all": float(np.max(rel)),
        "max_rel_error_active": float(np.max(rel[active])),
        "mean_rel_error_active": float(np.mean(rel[active])),
        "rel_tol": rel_tol,
        "verdict": bool(np.max(rel) < rel_tol),
    }


def _smooth_design(mesh: Q4Mesh) -> np.ndarray:
    """Fixed smooth design field, identical in physical coordinates at every
    refinement level: ``rho = 0.5 + 0.45 sin(pi x/Lx) cos(pi y/Ly)`` in
    ``[0.05, 0.95]``."""
    ny, nx = mesh.shape
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    gx, gy = np.meshgrid(x, y)
    return 0.5 + 0.45 * np.sin(np.pi * gx) * np.cos(np.pi * gy)


def h_refinement_study(
    *,
    levels: Sequence[int] = H_LEVELS,
    sens_elements: int = H_SENS_ELEMENTS,
    sens_seed: int = H_SENS_SEED,
) -> dict[str, Any]:
    """Criterion (e): compliance and sensitivity-error convergence orders.

    The design field is the *same physical field* at every level (element
    centres of a smooth analytic function), so the only changing quantity is
    the mesh size.  The sensitivity reference is the complex-step derivative
    (no truncation, no cancellation), so the measured error is the pure
    discretisation error of the adjoint sensitivity.
    """
    compliances: list[float] = []
    sens_errors: list[float] = []
    per_level: list[dict[str, Any]] = []
    for nlev in levels:
        problem = build_cantilever(nlev, nlev, volfrac=0.5)
        mesh = problem.mesh
        rho = _smooth_design(mesh)
        C, _, dc = adjoint_sensitivity(mesh, rho, problem.F, problem.fixed_dofs, penal=3.0)
        if C is None or dc is None:
            raise RuntimeError(f"level {nlev}: singular design")
        dc = np.asarray(dc, dtype=float).ravel()
        rng = np.random.default_rng(sens_seed)
        elems = np.sort(rng.choice(mesh.n_elems, size=min(sens_elements, mesh.n_elems),
                                   replace=False))
        cs = complex_step_sensitivity(
            mesh, rho, problem.F, problem.fixed_dofs,
            delta=1e-30, penal=3.0, elements=list(elems), workers=4,
        )
        cs = np.asarray(cs, dtype=float).ravel()
        err = float(np.linalg.norm(dc[elems] - cs) / np.linalg.norm(dc[elems]))
        compliances.append(float(C))
        sens_errors.append(err)
        per_level.append({
            "nelx": int(nlev),
            "n_elems": int(mesh.n_elems),
            "compliance": float(C),
            "sens_l2_rel_error": err,
            "n_sens_elements": int(elems.size),
        })

    c_orders = [
        float(convergence_order(compliances[i], compliances[i + 1], compliances[i + 2])["order"])
        for i in range(len(compliances) - 2)
    ]
    s_orders = [
        float(convergence_order(sens_errors[i], sens_errors[i + 1], sens_errors[i + 2])["order"])
        for i in range(len(sens_errors) - 2)
    ]
    min_c_order = min(c_orders)
    min_s_order = min(s_orders)
    return {
        "criterion": "h_refinement",
        "levels": [int(n) for n in levels],
        "per_level": per_level,
        "compliance_orders": [float(o) for o in c_orders],
        "sensitivity_orders": [float(o) for o in s_orders],
        "min_compliance_order": float(min_c_order),
        "min_sensitivity_order": float(min_s_order),
        "thresholds": {"compliance": COMPLIANCE_ORDER_MIN, "sensitivity": SENS_ORDER_MIN},
        "verdict": bool(min_c_order >= COMPLIANCE_ORDER_MIN
                        and min_s_order >= SENS_ORDER_MIN),
    }


def run_all(*, iters: int = 300, outdir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Run criteria (a)-(e) and write ``verification.json``."""
    t0 = time.time()
    fourier = run_fourier_acceptance(iters=iters)
    sens = sensitivity_consistency_10x10()
    href = h_refinement_study()
    out = {
        "node": "p495w3-n06-fem-simp-density-filter-sensitivity-maturity",
        "module": "tensorphysics.topology_optimization.simp",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fourier_checkerboard": fourier,
        "sensitivity_consistency": sens,
        "h_refinement": href,
        "verdicts": {
            **fourier["verdict"],
            "d_sensitivity_rel_lt_1e-4": sens["verdict"],
            "e_convergence_orders": href["verdict"],
        },
        "all_pass": bool(
            all(fourier["verdict"].values()) and sens["verdict"] and href["verdict"]
        ),
        "wall_seconds": time.time() - t0,
    }
    if outdir is not None:
        d = pathlib.Path(outdir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "verification.json").write_text(json.dumps(out, indent=2))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--iters", type=int, default=300)
    args = ap.parse_args(argv)
    out = run_all(iters=args.iters, outdir=args.outdir)
    print(json.dumps(out["verdicts"], indent=2))
    print("all_pass:", out["all_pass"])
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
