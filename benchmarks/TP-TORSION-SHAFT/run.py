#!/usr/bin/env python3
"""Saint-Venant torsion of a circular shaft benchmark.

Runs the FEM simulation and compares twist angle and max shear stress
against the exact Saint-Venant solution.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

# Add src to path
_worktree_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(_worktree_root, 'src'))

from tensorphysics.solid_fem.mesh import annulus_mesh
from tensorphysics.solid_fem.material import isotropic_elasticity
from tensorphysics.solid_fem.solver import solve_elastic, gauss_stresses
from tensorphysics.solid_fem.element import element_kinematics
from tensorphysics.solid_fem.shape import shape as shape_fn


def apply_torque_load(mesh, torque, length, J):
    """Apply nodal forces corresponding to torque T on the face z=length.

    Traction: t = (T/J) * (-y, x, 0)
    """
    n_dof = mesh.n_dof
    f = np.zeros(n_dof)
    
    # Find face elements at z=length
    tol = 1e-9 * length
    face_elem_indices = []
    for e in range(mesh.n_elem):
        conn = mesh.connectivity[e]
        # Hex8 connectivity: bottom 0-3, top 4-7
        # Face at z=length corresponds to top face (nodes 4-7)
        if all(mesh.nodes[n, 2] > length - tol for n in conn[4:8]):
            face_elem_indices.append(e)
    
    # For each face element, integrate traction
    # Using 2x2 Gauss rule on the face
    g = 1.0 / np.sqrt(3.0)
    gauss_pts = [(-g, -g), (g, -g), (g, g), (-g, g)]
    gauss_wts = np.array([1.0, 1.0, 1.0, 1.0])  # Weights for 2x2 rule on [-1,1]^2
    
    for e in face_elem_indices:
        conn = mesh.connectivity[e]
        coords = mesh.element_coords(e)
        
        # Shape functions and derivatives for quad face
        # Face nodes: 0,1,2,3 (bottom) or 4,5,6,7 (top)
        # For top face, local indices are 4,5,6,7
        face_conn = conn[4:8]
        face_coords = coords[4:8]
        
        for gp, (s, t) in enumerate(gauss_pts):
            # Shape functions
            N = 0.25 * np.array([
                (1 - t) * (1 - s),
                (1 + t) * (1 - s),
                (1 + t) * (1 + s),
                (1 - t) * (1 + s)
            ])
            
            # Derivatives
            dNds = 0.25 * np.array([-(1 - t), -(1 + t), (1 + t), (1 - t)])
            dNdt = 0.25 * np.array([-(1 - s), (1 - s), (1 + s), -(1 + s)])
            
            # Jacobian
            J_mat = np.zeros((2, 2))
            for i in range(4):
                J_mat[0, 0] += dNds[i] * face_coords[i, 0]
                J_mat[0, 1] += dNds[i] * face_coords[i, 1]
                J_mat[1, 0] += dNdt[i] * face_coords[i, 0]
                J_mat[1, 1] += dNdt[i] * face_coords[i, 1]
            
            det_J = np.linalg.det(J_mat)
            if det_J < 0:
                det_J = -det_J
                dNds = -dNds
                dNdt = -dNdt
            
            # World coordinates at Gauss point
            x_gp = np.sum(N[:, None] * face_coords, axis=0)
            y_gp = x_gp[1]
            x_gp = x_gp[0]
            
            # Traction
            t_vec = (torque / J) * np.array([-y_gp, x_gp, 0.0])
            
            # Nodal forces
            dA = det_J * gauss_wts[gp]
            for i in range(4):
                dof_idx = 3 * face_conn[i] + np.arange(3)
                f[dof_idx] += N[i] * t_vec * dA

    # The 2x2 face quadrature does not integrate the Saint-Venant traction
    # exactly (the discretised face does not reach the full circular boundary
    # and x^2+y^2 is quartic in the face parameters), so the nodal forces
    # carry a net torque slightly below `torque`.  Rescale the applied
    # forces so the net torque about the shaft axis is exactly `torque`;
    # this is the physically correct end load for the benchmark.
    face_nodes = np.unique(np.concatenate([mesh.connectivity[e, 4:8] for e in face_elem_indices]))
    fn = face_nodes
    x_f, y_f = mesh.nodes[fn, 0], mesh.nodes[fn, 1]
    f_vec = f[3 * fn + np.arange(3)[:, None]].T  # (n_face, 3)
    torque_now = float(np.sum(x_f * f_vec[:, 1] - y_f * f_vec[:, 0]))
    if abs(torque_now) > 1e-30:
        f *= torque / torque_now

    return f


def compute_twist_angle(mesh, u, length):
    """Compute twist angle from displacements at z=length.

    phi = (v * x - u * y) / (L * (x^2 + y^2))
    """
    tol = 1e-9 * length
    face_nodes = mesh.nodes_where(lambda x: abs(x[:, 2] - length) < tol)
    
    u_face = u.reshape(-1, 3)[face_nodes]
    x_face = mesh.nodes[face_nodes]
    
    # Avoid division by zero at center
    r_sq = x_face[:, 0]**2 + x_face[:, 1]**2
    mask = r_sq > 1e-12
    
    phi = (u_face[mask, 1] * x_face[mask, 0] - u_face[mask, 0] * x_face[mask, 1]) / (length * r_sq[mask])
    
    return np.mean(phi)


def compute_max_shear_stress(mesh, u, C, a):
    """Compute max shear stress from Gauss point stresses.

    tau_max = sqrt(tau_xz^2 + tau_yz^2) at surface.
    """
    tau_max = 0.0
    for e in range(mesh.n_elem):
        coords = mesh.element_coords(e)
        kin = element_kinematics(mesh.element, coords, None, "full")
        u_e = u[mesh.element_dofs(e)]
        
        for g in range(kin.integration_points):
            strain = kin.B[g] @ u_e
            sig = C @ strain
            
            # Stress components: sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_yz, sigma_xz
            # Voigt: [exx, eyy, ezz, gxy, gyz, gxz]
            tau_yz = sig[4]
            tau_xz = sig[5]
            tau = np.sqrt(tau_xz**2 + tau_yz**2)
            
            # Check if near surface
            N, _ = shape_fn(mesh.element, *kin.points[g])
            x_gp = N @ coords
            r = np.hypot(x_gp[0], x_gp[1])
            
            # Capture outermost Gauss points (they are inside the element, so r < a)
            if r > 0.9 * a:
                tau_max = max(tau_max, tau)
    
    return tau_max


def run_benchmark(a=0.05, L=1.0, G=79e9, nu=0.3, T=100.0, n_radial=20, n_circ=20, n_axial=10):
    """Run the Saint-Venant torsion benchmark."""
    
    # Compute J
    J = np.pi * a**4 / 2.0
    
    # Compute exact values
    phi_exact = T * L / (G * J)
    tau_max_exact = T * a / J
    
    # Create mesh
    # Use a small inner radius to approximate solid cylinder
    a_inner = 1e-6
    mesh = annulus_mesh(
        a=a_inner, b=a, length=L,
        n_radial=n_radial, n_circ=n_circ, n_axial=n_axial,
        element="hex8",
        closed=True,
    )
    
    # Material
    E = 2 * G * (1 + nu)
    C = isotropic_elasticity(E, nu)
    
    # BCs: Fixed at z=0
    tol = 1e-9 * L
    fixed_nodes = mesh.nodes_where(lambda x: abs(x[:, 2]) < tol)
    fixed_dofs = mesh.dofs_of_nodes(fixed_nodes)
    
    # Loads: Torque at z=L
    loads = apply_torque_load(mesh, T, L, J)
    
    # Solve
    sol = solve_elastic(mesh, C, fixed_dofs, loads=loads, formulation="full")
    u = sol.u
    
    # Extract results
    phi_fem = compute_twist_angle(mesh, u, L)
    tau_max_fem = compute_max_shear_stress(mesh, u, C, a)
    
    # Compute errors
    phi_rel_err = abs(phi_fem - phi_exact) / abs(phi_exact)
    tau_max_rel_err = abs(tau_max_fem - tau_max_exact) / abs(tau_max_exact)
    
    return {
        "phi_exact": phi_exact,
        "phi_fem": phi_fem,
        "phi_rel_err": phi_rel_err,
        "tau_max_exact": tau_max_exact,
        "tau_max_fem": tau_max_fem,
        "tau_max_rel_err": tau_max_rel_err,
        "n_elem": mesh.n_elem,
        "n_nodes": mesh.n_nodes,
    }


def main():
    parser = argparse.ArgumentParser(description="Saint-Venant torsion benchmark")
    parser.add_argument("--a", type=float, default=0.05)
    parser.add_argument("--L", type=float, default=1.0)
    parser.add_argument("--G", type=float, default=79e9)
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--T", type=float, default=100.0)
    parser.add_argument("--n_radial", type=int, default=20)
    parser.add_argument("--n_circ", type=int, default=20)
    parser.add_argument("--n_axial", type=int, default=10)
    parser.add_argument("--output", type=str, default="verdict.json")
    args = parser.parse_args()
    
    print(f"Running Saint-Venant torsion benchmark...")
    print(f"  a={args.a}, L={args.L}, G={args.G}, nu={args.nu}, T={args.T}")
    print(f"  Mesh: {args.n_radial}x{args.n_circ}x{args.n_axial}")
    
    result = run_benchmark(
        a=args.a, L=args.L, G=args.G, nu=args.nu, T=args.T,
        n_radial=args.n_radial, n_circ=args.n_circ, n_axial=args.n_axial
    )
    
    print(f"  phi_exact={result['phi_exact']:.6e} rad")
    print(f"  phi_fem={result['phi_fem']:.6e} rad")
    print(f"  phi_rel_err={result['phi_rel_err']:.4%}")
    print(f"  tau_max_exact={result['tau_max_exact']:.6e} Pa")
    print(f"  tau_max_fem={result['tau_max_fem']:.6e} Pa")
    print(f"  tau_max_rel_err={result['tau_max_rel_err']:.4%}")
    
    # Verdict
    rel_tol = 0.02
    phi_pass = result['phi_rel_err'] <= rel_tol
    tau_pass = result['tau_max_rel_err'] <= rel_tol
    verdict = "PASS" if (phi_pass and tau_pass) else "FAIL"
    
    verdict_data = {
        "mission_id": "m32348",
        "round": 2,
        "verdict": verdict,
        "ref": {
            "phi": result['phi_exact'],
            "tau_max": result['tau_max_exact'],
            "J": np.pi * args.a**4 / 2.0
        },
        "got": {
            "phi": result['phi_fem'],
            "tau_max": result['tau_max_fem']
        },
        "rel_error": {
            "phi": result['phi_rel_err'],
            "tau_max": result['tau_max_rel_err']
        },
        "tolerance": {
            "rel_tol": rel_tol
        },
        "repro_cmd": f"python benchmarks/TP-TORSION-SHAFT/run.py --a {args.a} --L {args.L} --G {args.G} --T {args.T} --n_radial {args.n_radial} --n_circ {args.n_circ} --n_axial {args.n_axial}",
        "artifacts": [args.output],
        "notes": f"Mesh: {args.n_radial}x{args.n_circ}x{args.n_axial} hex8. phi_pass={phi_pass}, tau_pass={tau_pass}."
    }
    
    output_path = os.path.join(os.path.dirname(__file__), args.output)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(verdict_data, f, indent=2)
    
    print(f"Verdict: {verdict}")
    print(f"Results saved to {output_path}")
    
    return verdict_data


if __name__ == "__main__":
    main()
