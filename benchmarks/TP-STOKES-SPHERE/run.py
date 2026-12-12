#!/usr/bin/env python3
"""Benchmark: Stokes flow past a sphere (TP-STOKES-SPHERE).

Verifies the FEM drag force against Stokes' law: F_d = 6 * pi * mu * U * a.

Uses TensorPhysics solid_fem with SRI formulation. The Stokes flow equations
(-grad p + mu*laplacian(u) = 0, div(u) = 0) are mapped to incompressible
linear elasticity (nu -> 0.5) with the SRI (Selective Reduced Integration)
formulation to handle the incompressibility constraint.

Mesh: structured hex8 in spherical coordinates, naturally conforming to the
sphere surface. This ensures proper boundary condition enforcement on the
sphere surface.

Key insight: We use a large domain (L = 1.0, 100 sphere diameters) to
approximate the unbounded domain, reducing wall effects.
"""
import sys
import os
import json
import numpy as np
from scipy.sparse.linalg import spsolve

# Add TensorPhysics source to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorphysics.solid_fem.spherical_mesh import spherical_shell_mesh
from tensorphysics.solid_fem.element import element_stiffness
from tensorphysics.solid_fem.solver import solve_dirichlet, assemble_stiffness
from tensorphysics.solid_fem.shape import default_rule
from tensorphysics.solid_fem.material import isotropic_elasticity


def compute_drag_from_sphere_surface(mesh, u, C, sphere_nodes):
    """Compute drag force by summing nodal forces on sphere surface nodes."""
    n = mesh.n_dof
    F = np.zeros(n)
    
    for e in range(mesh.n_elem):
        coords = mesh.element_coords(e)
        dofs = mesh.element_dofs(e)
        ke = element_stiffness(mesh.element, coords, C, 
                               rule=default_rule(mesh.element), 
                               formulation="sri")
        u_e = u[dofs]
        f_el = ke @ u_e
        
        el_nodes = mesh.connectivity[e]
        for i, node_idx in enumerate(el_nodes):
            if node_idx in sphere_nodes:
                F[3 * node_idx:3 * node_idx + 3] += f_el[3 * i:3 * i + 3]
    
    F_z_sphere = F[2::3].sum()
    return abs(F_z_sphere)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Stokes flow past a sphere benchmark')
    parser.add_argument('--a', type=float, default=0.01, help='Sphere radius (m)')
    parser.add_argument('--U', type=float, default=0.01, help='Sphere velocity (m/s)')
    parser.add_argument('--mu', type=float, default=1.0, help='Dynamic viscosity (Pa.s)')
    parser.add_argument('--rho', type=float, default=1000.0, help='Fluid density (kg/m^3)')
    parser.add_argument('--nu_fluid', type=float, default=0.001, help='Kinematic viscosity (m^2/s)')
    parser.add_argument('--L', type=float, default=1.0, help='Domain outer radius (m)')
    parser.add_argument('--n_radial', type=int, default=8, help='Radial mesh resolution')
    parser.add_argument('--n_theta', type=int, default=24, help='Polar angle mesh resolution')
    parser.add_argument('--n_phi', type=int, default=48, help='Azimuthal angle mesh resolution')
    args = parser.parse_args()
    
    # Parameters
    a = args.a
    U = args.U
    mu = args.mu
    rho = args.rho
    nu_fluid = args.nu_fluid
    L = args.L
    n_radial = args.n_radial
    n_theta = args.n_theta
    n_phi = args.n_phi
    
    # Compute Reynolds number
    Re = U * a / nu_fluid
    print(f"Reynolds number: Re = U*a/nu = {U}*{a}/{nu_fluid} = {Re}")
    print(f"Domain: spherical shell r=[{a}, {L}], sphere radius a = {a}")
    print(f"Domain size / sphere diameter = {2*L / (2*a):.1f}")
    
    # For Stokes flow analogy with incompressible elasticity:
    mu_solid = mu
    nu_solid = 0.4999
    E = 2.0 * mu_solid * (1.0 + nu_solid)
    
    print(f"Solid parameters: E = {E:.6e} Pa, nu = {nu_solid}")
    
    # Generate spherical shell mesh
    print(f"Generating spherical shell mesh: {n_radial}x{n_theta}x{n_phi}...")
    mesh = spherical_shell_mesh(a, L, n_radial, n_theta, n_phi)
    print(f"Mesh: {mesh.n_elem} elements, {mesh.n_nodes} nodes, {mesh.n_dof} DOFs")
    
    # Material stiffness matrix
    C = isotropic_elasticity(E, nu_solid)
    
    # Identify boundary nodes
    dists = np.linalg.norm(mesh.nodes, axis=1)
    sphere_tol = 1e-6 * a
    sphere_nodes = np.where(np.abs(dists - a) < sphere_tol)[0]
    outer_tol = 1e-6 * L
    outer_nodes = np.where(np.abs(dists - L) < outer_tol)[0]
    
    print(f"Sphere surface nodes (r={a}): {len(sphere_nodes)}")
    print(f"Outer boundary nodes (r={L}): {len(outer_nodes)}")
    
    if len(sphere_nodes) == 0:
        print("ERROR: No sphere surface nodes found!")
        sys.exit(1)
    
    # Fixed DOFs
    fixed_dofs = np.union1d(mesh.dofs_of_nodes(outer_nodes), mesh.dofs_of_nodes(sphere_nodes))
    
    # Fixed values
    fixed_vals = np.zeros(len(fixed_dofs))
    sphere_dofs = mesh.dofs_of_nodes(sphere_nodes, component=2)
    sphere_dofs_indices = np.where(np.isin(fixed_dofs, sphere_dofs))[0]
    fixed_vals[sphere_dofs_indices] = U
    
    # Assemble and solve
    print("Assembling stiffness matrix (SRI formulation)...")
    K = assemble_stiffness(mesh, C, rule=default_rule(mesh.element), formulation="sri")
    
    print("Solving linear system...")
    u = solve_dirichlet(K, np.zeros(mesh.n_dof), fixed_dofs, fixed_vals)
    
    print(f"Max displacement: {np.max(np.abs(u)):.6e}")
    
    # Compute drag force
    F_drag = compute_drag_from_sphere_surface(mesh, u, C, sphere_nodes)
    
    # Reference value (Stokes' law for unbounded domain)
    F_d_ref = 6.0 * np.pi * mu * U * a
    
    rel_error = abs(F_drag - F_d_ref) / F_d_ref
    
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"Numerical Drag: {F_drag:.6e} N")
    print(f"Reference Drag (Stokes' law): {F_d_ref:.6e} N")
    print(f"Relative Error: {rel_error:.4%}")
    print(f"{'='*60}")
    
    # Save results
    results = {
        "F_d_numerical": float(F_drag),
        "F_d_reference": float(F_d_ref),
        "rel_error": float(rel_error),
        "mesh_elements": mesh.n_elem,
        "mesh_nodes": mesh.n_nodes,
        "mesh_dofs": mesh.n_dof,
        "sphere_surface_nodes": len(sphere_nodes),
        "outer_boundary_nodes": len(outer_nodes),
        "Re": float(Re),
        "nu_solid": float(nu_solid),
        "tolerance": 0.02
    }
    
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\nResults saved to results.json")
    
    if rel_error < 0.02:
        print("VERDICT: PASS")
    else:
        print("VERDICT: FAIL")
    
    return results


if __name__ == "__main__":
    main()
