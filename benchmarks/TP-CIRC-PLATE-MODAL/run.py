#!/usr/bin/env python3
"""Benchmark TP-CIRC-PLATE-MODAL: clamped circular Kirchhoff plate free vibration.

Verifies the TensorPhysics axisymmetric plate FEM (consistent mass) against
the Leissa (1969) Table 2.1 fundamental frequency parameter.

Method
------
The stiffness matrix K is taken from the existing platform capability
``tensorphysics.plate_shell.clamped_circular_plate_fe.ClampedCircularPlateFE``
(Hermite cubic radial elements, clamped edge w=0, dw/dr=0, symmetry dw/dr=0
at r=0).  The consistent mass matrix is assembled with the same Hermite
basis:

    M_e[i,j] = 2 pi * rho h * integral_{r0}^{r1} r N_i N_j dr

and the generalised eigenvalue problem

    K phi = omega^2 M phi

is solved with ``scipy.sparse.linalg.eigsh`` (shift-invert, sigma=0).  The
dimensionless frequency parameter

    lambda^2 = omega^2 a^4 rho h / D

is compared against the Leissa reference 10.215826229867284 (root of
J0(lambda) I1(lambda) + I0(lambda) J1(lambda) = 0, independently
re-verified with scipy brentq and mpmath 50-digit arithmetic in this
mission; see case.json ref_verification_m35382).

Usage (task-suggested command):
    python benchmarks/TP-CIRC-PLATE-MODAL/run.py --a 1.0 --h 0.02 --E 200e9 --nu 0.3 --rho 7850
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorphysics.plate_shell.circular_plate_fe import _hermite_basis
from tensorphysics.plate_shell.clamped_circular_plate_fe import ClampedCircularPlateFE

HERE = Path(__file__).resolve().parent

#: Leissa (1969) NASA SP-160, Table 2.1, clamped circular plate, n=0
#: fundamental frequency parameter lambda^2.
REF_LAM2 = 10.215826229867284
REL_TOL = 0.02
N_MODES = 3


def consistent_mass_matrix(fe: ClampedCircularPlateFE, rho_h: float,
                           n_gauss: int = 8):
    """Consistent mass matrix for the axisymmetric plate (2 pi rho h r N N^T)."""
    rows, cols, vals = [], [], []
    for e in range(fe.n_elem):
        n0, n1 = fe._element_nodes(e)
        r0, r1 = n0 * fe.le, (n0 + 1) * fe.le
        gx, gw = np.polynomial.legendre.leggauss(n_gauss)
        Me = np.zeros((4, 4))
        for xi, wgt in zip(gx, gw):
            t = 0.5 * (1.0 + xi)
            r = 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * xi
            h, _, _ = _hermite_basis(t)
            Me += wgt * 0.5 * (r1 - r0) * r * np.outer(h, h)
        Me *= 2.0 * np.pi * rho_h
        dofs = [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1]
        for i in range(4):
            for j in range(4):
                rows.append(dofs[i])
                cols.append(dofs[j])
                vals.append(float(Me[i, j]))
    return coo_matrix((np.array(vals), (np.array(rows), np.array(cols))),
                      shape=(fe.ndof, fe.ndof)).tocsr()


def solve_modal(a: float, D: float, nu: float, rho_h: float, n_elem: int):
    """Lowest N_MODES eigenpairs of the clamped axisymmetric plate."""
    fe = ClampedCircularPlateFE(a=a, D=D, nu=nu, n_elem=n_elem)
    K, _ = fe.assemble()
    M = consistent_mass_matrix(fe, rho_h)
    cons = fe.boundary_conditions()
    fixed = np.array(sorted(cons.keys()), dtype=int)
    free = np.setdiff1d(np.arange(fe.ndof), fixed)
    Kff = K[free][:, free].tocsc()
    Mff = M[free][:, free].tocsc()
    w2, phi = eigsh(Kff, M=Mff, k=N_MODES, sigma=0.0, which="LM")
    order = np.argsort(w2)
    w2 = w2[order]
    phi = phi[:, order]
    # embed back into full DOF vector (w DOFs at even indices)
    u = np.zeros(fe.ndof)
    u[free] = phi[:, 0]
    r = np.linspace(0.0, a, n_elem + 1)
    return {
        "n_elem": n_elem,
        "omega2": [float(x) for x in w2],
        "omega": [float(np.sqrt(x)) for x in w2],
        "lam2": [float(np.sqrt(x) * a**2 * np.sqrt(rho_h / D)) for x in w2],
        "r": [float(x) for x in r],
        "mode1_w": [float(x) for x in u[0::2]],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=float, default=1.0, help="plate radius [m]")
    ap.add_argument("--h", type=float, default=0.02, help="plate thickness [m]")
    ap.add_argument("--E", type=float, default=200e9, help="Young modulus [Pa]")
    ap.add_argument("--nu", type=float, default=0.3, help="Poisson ratio")
    ap.add_argument("--rho", type=float, default=7850.0, help="density [kg/m^3]")
    ap.add_argument("--n_radial", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()

    D = args.E * args.h**3 / (12.0 * (1.0 - args.nu**2))
    rho_h = args.rho * args.h
    t0 = time.time()

    meshes = [solve_modal(args.a, D, args.nu, rho_h, n) for n in args.n_radial]
    wall = time.time() - t0

    finest = meshes[-1]
    got_lam2 = finest["lam2"][0]
    rel_err = abs(got_lam2 - REF_LAM2) / abs(REF_LAM2)
    verdict = "PASS" if rel_err <= REL_TOL else "FAIL"

    results = {
        "code": "TP-CIRC-PLATE-MODAL",
        "params": {
            "a_m": args.a, "h_m": args.h, "E_Pa": args.E, "nu": args.nu,
            "rho_kg_m3": args.rho, "D_Nm": D, "rho_h_kg_m2": rho_h,
            "bc": "clamped edge (w=0, dw/dr=0), symmetry dw/dr=0 at r=0",
            "element": "Hermite cubic radial, consistent mass, eigsh shift-invert",
        },
        "ref": {
            "lambda2": REF_LAM2,
            "source": "Leissa (1969) Vibration of Plates, NASA SP-160, Table 2.1",
        },
        "meshes": meshes,
        "got": {"lambda2_f1": got_lam2,
                "omega1_rad_s": finest["omega"][0],
                "f1_Hz": finest["omega"][0] / (2.0 * np.pi)},
        "rel_error": {"lambda2_f1": rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "lambda^2"},
        "verdict": verdict,
        "wall_s": wall,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=1))

    verdict_doc = {
        "mission_id": "m35382",
        "round": 1,
        "verdict": verdict,
        "ref": {"lambda2": REF_LAM2,
                "source": "Leissa (1969) NASA SP-160 Table 2.1; independently "
                          "re-verified (brentq + mpmath 50 dps) in this mission"},
        "got": {"lambda2": got_lam2,
                "omega1_rad_s": finest["omega"][0],
                "f1_Hz": finest["omega"][0] / (2.0 * np.pi),
                "n_radial_elements": finest["n_elem"]},
        "rel_error": {"lambda2": rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "lambda^2"},
        "repro_cmd": "python benchmarks/TP-CIRC-PLATE-MODAL/run.py --a 1.0 --h 0.02 --E 200e9 --nu 0.3 --rho 7850",
        "artifacts": [
            "benchmarks/TP-CIRC-PLATE-MODAL/results.json",
            "benchmarks/TP-CIRC-PLATE-MODAL/verdict.json",
        ],
        "notes": (
            f"finest mesh n={finest['n_elem']}: lambda2 = {got_lam2:.9f} vs ref "
            f"{REF_LAM2} (rel err {rel_err:.3e}); all meshes: "
            + ", ".join(f"n={m['n_elem']}: {m['lam2'][0]:.6f}" for m in meshes)
            + f"; wall {wall:.1f}s"
        ),
    }
    (args.out / "verdict.json").write_text(json.dumps(verdict_doc, indent=1))

    print(json.dumps({"verdict": verdict, "got": verdict_doc["got"],
                      "rel_error": verdict_doc["rel_error"],
                      "wall_s": wall}, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
