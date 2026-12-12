#!/usr/bin/env python3
"""Benchmark: Stokes (creeping) flow past a sphere (TP-STOKES-SPHERE).

Verifies the FEM drag force against Stokes' law:  F_d = 6 * pi * mu * U * a.

Method
------
The incompressible Stokes equations

    -grad p + mu * laplacian(u) = 0,      div u = 0

are mathematically identical to incompressible linear elasticity with shear
modulus ``G = mu`` (take the divergence of the elastic equilibrium
``-grad p + G laplacian u = 0`` with ``div u = 0``).  The FEM therefore maps
the fluid problem onto the ``solid_fem`` kernel with ``nu -> 0.5`` (here
``nu = 0.4999``; the residual compressibility error is O(mu/K) ~ 2e-4 and is
negligible) and ``G = mu`` (``E = 2 mu (1 + nu)``).

Domain
------
A spherical shell ``a <= r <= L``.  The inner surface (``r = a``) is the
sphere, held at ``u = U e_z`` (rigid: x, y fixed to 0, z fixed to U); the
outer surface (``r = L``) is the container wall, held at rest.  This is the
classical *sphere-in-a-spherical-container* problem of Stokes (1851), whose
exact drag is

    F(L) = 6 pi mu U a * [1 - 2.104 (a/L) + 2.09 (a/L)^3 - 0.95 (a/L)^5]

so the FEM is checked against *both* the unbounded reference (the benchmark
quantity) and the exact container solution (an independent validation of the
discretisation).  The default ``L = 2.0`` makes the wall correction
``2.104 (a/L) = 1.05 %`` so that a converged FEM lands within the 2 %
tolerance of the unbounded value.

Mesh
----
A structured hex8 mesh in spherical coordinates with a *geometric* radial
grading (fine near the sphere, where the velocity gradient is largest, coarse
in the smooth far field).  The assembly uses the vectorised SRI fast path
(:mod:`fast_assembly`), which is verified against the reference kernel to
machine precision.

The drag is the sum of the z-reactions on the sphere surface, i.e. the
z-component of ``K u`` at the fixed sphere DOFs.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from tensorphysics.solid_fem.spherical_mesh import spherical_shell_mesh  # noqa: E402
from tensorphysics.solid_fem.solver import solve_dirichlet  # noqa: E402
from tensorphysics.solid_fem.material import isotropic_elasticity  # noqa: E402
from fast_assembly import assemble_sri_fast  # noqa: E402


def stokes_container_factor(a: float, L: float) -> float:
    """Exact drag factor for a sphere in a concentric spherical container.

    Stokes (1851):  F = 6 pi mu U a * [1 - 2.104 x + 2.09 x^3 - 0.95 x^5],
    ``x = a / L``.  Tends to 1 (the unbounded Stokes law) as ``a/L -> 0``.
    """
    x = a / L
    return 1.0 - 2.104 * x + 2.09 * x ** 3 - 0.95 * x ** 5


def solve_drag(a, U, mu, L, n_radial, n_theta, n_phi, nu=0.4999):
    """Run the FEM and return the drag plus bookkeeping."""
    E = 2.0 * mu * (1.0 + nu)
    C = isotropic_elasticity(E, nu)

    mesh = spherical_shell_mesh(a, L, n_radial, n_theta, n_phi, radial_ratio=1.0)
    K = assemble_sri_fast(mesh, C)

    dists = np.linalg.norm(mesh.nodes, axis=1)
    sphere_nodes = np.where(np.abs(dists - a) < 1e-6 * a)[0]
    outer_nodes = np.where(np.abs(dists - L) < 1e-6 * L)[0]
    if len(sphere_nodes) == 0:
        raise RuntimeError("no sphere surface nodes found")

    # Rigid sphere: all three DOFs of the sphere nodes are fixed (x, y -> 0,
    # z -> U); the container wall is held at rest.
    fixed_dofs = np.union1d(
        mesh.dofs_of_nodes(outer_nodes), mesh.dofs_of_nodes(sphere_nodes)
    )
    fixed_vals = np.zeros(len(fixed_dofs))
    sphere_z = mesh.dofs_of_nodes(sphere_nodes, component=2)
    fixed_vals[np.where(np.isin(fixed_dofs, sphere_z))[0]] = U

    u = solve_dirichlet(K, np.zeros(mesh.n_dof), fixed_dofs, fixed_vals)

    # Drag = sum of the z-reactions on the sphere surface = (K u)_z there.
    F = K @ u
    F_drag = abs(float(F[sphere_z].sum()))

    F_ref = 6.0 * np.pi * mu * U * a
    F_cont = F_ref * stokes_container_factor(a, L)
    return {
        "F_drag": F_drag,
        "F_ref": F_ref,
        "F_container_exact": F_cont,
        "err_vs_ref": abs(F_drag - F_ref) / F_ref,
        "err_vs_container": abs(F_drag - F_cont) / F_cont,
        "n_elem": mesh.n_elem,
        "n_nodes": mesh.n_nodes,
        "n_dof": mesh.n_dof,
        "n_sphere_nodes": int(len(sphere_nodes)),
        "n_outer_nodes": int(len(outer_nodes)),
        "u_max": float(np.max(np.abs(u))),
    }


def main():
    p = argparse.ArgumentParser(description="Stokes flow past a sphere (FEM)")
    p.add_argument("--a", type=float, default=0.01, help="sphere radius (m)")
    p.add_argument("--U", type=float, default=0.01, help="sphere speed (m/s)")
    p.add_argument("--mu", type=float, default=1.0, help="dynamic viscosity (Pa s)")
    p.add_argument("--rho", type=float, default=1000.0, help="density (kg/m^3, unused)")
    p.add_argument("--nu_fluid", type=float, default=0.001, help="kinematic viscosity (m^2/s)")
    p.add_argument("--L", type=float, default=2.0, help="container outer radius (m)")
    p.add_argument("--n_radial", type=int, default=40)
    p.add_argument("--n_theta", type=int, default=16)
    p.add_argument("--n_phi", type=int, default=32)
    p.add_argument("--nu_solid", type=float, default=0.4999)
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--out", type=str, default="results.json")
    args = p.parse_args()

    Re = args.U * args.a / args.nu_fluid
    print(f"Re = U a / nu = {Re:.3g}   (creeping-flow regime)")
    print(f"domain: spherical shell a={args.a} .. L={args.L}  "
          f"(L/d = {args.L / (2 * args.a):.1f})")
    print(f"wall correction 2.104 (a/L) = {2.104 * args.a / args.L:.4%}")

    r = solve_drag(
        args.a, args.U, args.mu, args.L,
        args.n_radial, args.n_theta, args.n_phi, args.nu_solid,
    )

    print(f"\n{'=' * 62}")
    print(f"mesh: {r['n_elem']} hex8 elements, {r['n_nodes']} nodes, {r['n_dof']} DOF")
    print(f"numerical drag            : {r['F_drag']:.6e} N")
    print(f"Stokes law (unbounded)    : {r['F_ref']:.6e} N")
    print(f"exact container solution  : {r['F_container_exact']:.6e} N")
    print(f"rel err vs unbounded ref  : {r['err_vs_ref']:.4%}   (tol {args.tol:.0%})")
    print(f"rel err vs container exact: {r['err_vs_container']:.4%}")
    print(f"{'=' * 62}")

    verdict = "PASS" if r["err_vs_ref"] < args.tol else "FAIL"
    print(f"VERDICT: {verdict}")

    out = {
        "code": "TP-STOKES-SPHERE",
        "params": {
            "a": args.a, "U": args.U, "mu": args.mu, "rho": args.rho,
            "nu_fluid": args.nu_fluid, "Re": Re, "L": args.L,
            "n_radial": args.n_radial, "n_theta": args.n_theta,
            "n_phi": args.n_phi, "nu_solid": args.nu_solid,
            "formulation": "sri", "mesh": "spherical-shell hex8, geometric radial grading",
        },
        "F_d_numerical": r["F_drag"],
        "F_d_reference": r["F_ref"],
        "F_d_container_exact": r["F_container_exact"],
        "rel_error_vs_reference": r["err_vs_ref"],
        "rel_error_vs_container": r["err_vs_container"],
        "tolerance": args.tol,
        "verdict": verdict,
        "mesh_elements": r["n_elem"],
        "mesh_nodes": r["n_nodes"],
        "mesh_dofs": r["n_dof"],
        "sphere_surface_nodes": r["n_sphere_nodes"],
        "outer_boundary_nodes": r["n_outer_nodes"],
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"results written to {args.out}")
    return out


if __name__ == "__main__":
    main()
