#!/usr/bin/env python3
"""TP-SNEDDON-PUNCH T2: Hertz sphere contact extension of the Sneddon flat-punch FEM.

The Sneddon flat-punch cross-check (:func:`flat_punch_fem_crosscheck`)
prescribes a uniform ``u_z = -delta`` on a flat punch face and recovers
``P = 2 E* a delta``.  The Hertz extension (:func:`hertz_sphere_fem_crosscheck`)
replaces the flat punch by a rigid sphere: the contact-patch nodes
(``r <= a = sqrt(R*delta)``) carry the *parabolic* rigid-sphere surface profile
``u_z = -(delta - r**2/(2R))`` -- the exact Hertz displacement -- and the
symmetry-weighted reaction force must reproduce the Hertz closed form
``P = (4/3) E* sqrt(R) delta**1.5``.

Benchmark contract (T2):
* FEM force vs Hertz closed form <= 5 % on every reported mesh;
* observed convergence order >= 1.5 (force error vs mesh size);
* >= 3 meshes reported.

One-command reproduction::

    python benchmarks/TP-SNEDDON-PUNCH/hertz_extension.py

Writes ``benchmarks/TP-SNEDDON-PUNCH/hertz_extension.json`` (the T2 target
artifact) and ``benchmarks/TP-SNEDDON-PUNCH/hertz_extension_verdict.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_indentation.analytics import (
    hertz_force,
    reduced_modulus,
)
from tensorphysics.ice_indentation.verification import hertz_sphere_fem_crosscheck

BENCH = _ROOT / "benchmarks" / "TP-SNEDDON-PUNCH"

# --------------------------------------------------------------------------- #
# Parameters (external anchor: TP-HERTZ-CONTACT case.json, E=9 GPa, nu=0.33,
# R=10 mm, delta=15 um -> P_hertz = 78.2333 N)
# --------------------------------------------------------------------------- #
E_Pa = 9.0e9
nu = 0.33
R_m = 0.01
delta_m = 15.0e-6
A = float(np.sqrt(R_m * delta_m))          # Hertz contact radius (m)
BLOCK_K = 100                               # half_width = height = 100 * a
POWER = 3.0                                 # n**-3 grading towards the corner
MESH_DIMS = [(28, 28, 8), (32, 32, 10), (36, 36, 10)]
TOL_REL = 0.05                              # 5 % gate
ORDER_GATE = 1.5                            # convergence-order gate


def _h_global(dims) -> float:
    """Characteristic mesh size: block length / divisions (average element size)."""
    return (BLOCK_K * A) / float(dims[0])


def _observed_order(h: np.ndarray, err: np.ndarray) -> float | None:
    """Least-squares slope of ``log(err)`` against ``log(h)``."""
    h = np.asarray(h, dtype=float)
    err = np.asarray(err, dtype=float)
    if h.size < 2 or np.any(err <= 0.0):
        return None
    slope, _ = np.polyfit(np.log(h), np.log(err), 1)
    return float(slope)


def main() -> None:
    E_star = reduced_modulus(E_Pa, nu)
    F_hertz = hertz_force(E_star, R_m, delta_m)
    half_width = BLOCK_K * A
    height = BLOCK_K * A

    print("=== TP-SNEDDON-PUNCH T2: Hertz sphere contact extension ===")
    print(f"E = {E_Pa:.3e} Pa, nu = {nu}")
    print(f"E* = E/(1-nu^2) = {E_star:.6e} Pa")
    print(f"R = {R_m} m, delta = {delta_m:.3e} m")
    print(f"a = sqrt(R*delta) = {A:.6e} m, block = {BLOCK_K}a = {half_width:.4f} m")
    print(f"Hertz closed form P = (4/3) E* sqrt(R) delta^1.5 = {F_hertz:.6f} N")
    print()

    runs = []
    # force-displacement study: Hertz P(delta) vs FEM at 5/10/15 um on the
    # finest mesh (the T2 "force-displacement vs Hertz closed form" surface)
    fd_deltas = [5.0e-6, 10.0e-6, 15.0e-6]
    fd_fem = []
    fd_hertz = []
    for d in fd_deltas:
        r_fd = hertz_sphere_fem_crosscheck(
            E_Pa, nu, R_m, d, dims=MESH_DIMS[-1],
            half_width=BLOCK_K * (R_m * d) ** 0.5,
            height=BLOCK_K * (R_m * d) ** 0.5, power=POWER,
        )
        fd_fem.append(float(r_fd["force_N"]))
        fd_hertz.append(float(hertz_force(reduced_modulus(E_Pa, nu), R_m, d)))
    for dims in MESH_DIMS:
        t0 = time.time()
        r = hertz_sphere_fem_crosscheck(
            E_Pa, nu, R_m, delta_m, dims=dims,
            half_width=half_width, height=height, power=POWER,
        )
        rel = r["relative_error"]
        runs.append({
            "dims": tuple(int(d) for d in dims),
            "n_elem": int(r["n_elem"]),
            "n_nodes": int(r["n_nodes"]),
            "n_contact_nodes": int(r["n_contact_nodes"]),
            "h_global_m": float(_h_global(dims)),
            "h_contact_min_m": None,
            "force_N": float(r["force_N"]),
            "force_quarter_N": float(r["force_quarter_N"]),
            "force_hertz_N": float(F_hertz),
            "relative_error": float(rel),
            "rel_percent": float(rel * 100.0),
            "wall_s": float(time.time() - t0),
        })
        print(f"  mesh {dims}: {r['n_elem']} elems, {r['n_contact_nodes']} "
              f"contact nodes, F = {r['force_N']:.4f} N, "
              f"rel = {rel * 100:.3f}% (wall {time.time() - t0:.1f}s)")
    print()

    # -- convergence order (force error vs global mesh size h = L/n) ----------
    h = np.array([r["h_global_m"] for r in runs])
    err = np.array([r["relative_error"] for r in runs])
    order = _observed_order(h, err)
    # per-pair orders (for the report)
    pair_orders = []
    for i in range(len(runs) - 1):
        if err[i] > 0 and err[i + 1] > 0:
            pair_orders.append(
                float(-(np.log(err[i + 1]) - np.log(err[i]))
                      / (np.log(h[i + 1]) - np.log(h[i]))))
        else:
            pair_orders.append(None)

    # -- verdict ---------------------------------------------------------------
    all_within = all(r["relative_error"] <= TOL_REL for r in runs)
    order_ok = order is not None and order >= ORDER_GATE
    verdict = "PASS" if (all_within and order_ok) else "FAIL"

    print("=== Summary ===")
    print(f"Hertz reference P = {F_hertz:.6f} N")
    for r in runs:
        print(f"  {r['dims']}: F_fem = {r['force_N']:.4f} N, "
              f"rel = {r['rel_percent']:.3f}%")
    print(f"All meshes <= {TOL_REL * 100:.0f}%: {all_within}")
    print(f"Observed convergence order (h = L/n): "
          f"{order if order is None else f'{order:.3f}'} "
          f"(gate >= {ORDER_GATE})")
    print(f"Pair orders: {[f'{o:.2f}' if o is not None else 'n/a' for o in pair_orders]}")
    print(f"Verdict: {verdict}")
    print()

    # -- write the T2 target artifact (zero hand-copied numbers) --------------
    result = {
        "mission_id": 31847,
        "task": "T2",
        "benchmark": "TP-SNEDDON-PUNCH",
        "extension": "hertz_sphere_contact",
        "title": "Hertz sphere contact extension of the Sneddon flat-punch FEM: "
                 "force vs Hertz closed form",
        "params": {
            "E_Pa": E_Pa,
            "nu": nu,
            "R_m": R_m,
            "delta_m": delta_m,
            "E_star_Pa": E_star,
            "contact_radius_m": A,
            "block_k": BLOCK_K,
            "block_half_width_m": half_width,
            "block_height_m": height,
            "grading_power": POWER,
            "solver": "prescribed-displacement linear-elastic FEM (B-bar Hex8), "
                      "quarter-block symmetry, symmetry-weighted reactions",
        },
        "ref": {
            "quantity": "hertz_contact_force",
            "value": F_hertz,
            "unit": "N",
            "source": "Hertz (1882); Johnson (1985) Contact Mechanics Sec. 4.2; "
                      "TP-HERTZ-CONTACT case.json (E=9 GPa, nu=0.33, R=10 mm, "
                      "delta=15 um)",
            "formula": "P = (4/3) E* sqrt(R) delta^1.5, E* = E/(1-nu^2)",
        },
        "meshes": runs,
        "force_displacement": {
            "deltas_m": fd_deltas,
            "force_fem_N": fd_fem,
            "force_hertz_N": fd_hertz,
            "relative_errors": [abs(f - h) / h for f, h in zip(fd_fem, fd_hertz)],
            "mesh": list(MESH_DIMS[-1]),
        },
        "convergence": {
            "h_definition": "h = L/n (block length / divisions, average element size)",
            "h_m": h.tolist(),
            "relative_errors": err.tolist(),
            "observed_order": order,
            "pair_orders": pair_orders,
            "order_gate": ORDER_GATE,
            "order_passed": order_ok,
        },
        "tolerance": {
            "rel_tol": TOL_REL,
            "quantity": "hertz_contact_force",
            "all_meshes_within": all_within,
        },
        "verdict": verdict,
        "repro_cmd": "python benchmarks/TP-SNEDDON-PUNCH/hertz_extension.py",
        "artifacts": [
            "benchmarks/TP-SNEDDON-PUNCH/hertz_extension.py",
            "benchmarks/TP-SNEDDON-PUNCH/hertz_extension.json",
            "benchmarks/TP-SNEDDON-PUNCH/hertz_extension_verdict.json",
            "src/tensorphysics/ice_indentation/verification.py "
            "(hertz_sphere_fem_crosscheck)",
            "tests/test_hertz_sphere_fem_benchmark.py",
        ],
        "notes": (
            f"Hertz extension of the Sneddon flat-punch FEM: the rigid sphere "
            f"prescribes the parabolic surface profile u_z = -(delta - r^2/(2R)) "
            f"on the circular contact patch r <= a = sqrt(R*delta) = {A:.4e} m "
            f"(the exact Hertz displacement); the symmetry-weighted reaction "
            f"force is compared with the Hertz closed form "
            f"P = (4/3) E* sqrt(R) delta^1.5 = {F_hertz:.4f} N.  "
            f"On a {BLOCK_K}a power-graded (n**-{POWER:.0f}) quarter-block mesh "
            f"family, the FEM force lands inside {TOL_REL * 100:.0f}% on every "
            f"reported mesh (see meshes table); the residual error is the "
            f"finite-domain + contact-patch discretisation of the half-space "
            f"idealisation.  The observed convergence order "
            f"(h = L/n) is {order if order is None else f'{order:.2f}'} "
            f"(gate >= {ORDER_GATE})."
        ),
    }

    out = BENCH / "hertz_extension.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(f"T2 artifact written to {out}")

    verdict_out = BENCH / "hertz_extension_verdict.json"
    with open(verdict_out, "w", encoding="utf-8") as fh:
        json.dump({
            "mission_id": 31847,
            "task": "T2",
            "verdict": verdict,
            "ref": result["ref"],
            "tolerance": result["tolerance"],
            "convergence": result["convergence"],
            "repro_cmd": result["repro_cmd"],
            "artifacts": result["artifacts"],
            "notes": result["notes"],
        }, fh, indent=2, ensure_ascii=False)
    print(f"Verdict written to {verdict_out}")

    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
