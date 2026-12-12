#!/usr/bin/env python3
"""Benchmark: Stokes flow past a sphere (TP-STOKES-SPHERE).

Debug version to diagnose solver issues.
"""
import sys
import os
import json
import numpy as np
from scipy.sparse.linalg import spsolve

# Add TensorPhysics source to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorphysics.solid_fem.mesh import box_mesh, SolidMesh
from tensorphysics.solid_fem.element import element_stiffness
from tensorphysics.solid_fem.solver import solve_dirichlet, assemble_stiffness
from tensorphysics.solid_fem.shape import default_rule

def generate_fluid_mesh(a, L, nx, ny, nz):
    """Generate a structured hex8 mesh of a cube with a spherical hole."""
    mesh_full = box_mesh(dims=(nx, ny, nz), lengths=(L, L, L), origin=(-L/2, -L/2, -L/2))
    
    # Identify elements whose centroid is inside the sphere
    inside = []
    for e in range(mesh_full.n_elem):
        coords = mesh_full.element_coords(e)
        centroid = coords.mean(axis=0)
        if np.linalg.norm(centroid) < a:
            inside.append(e)
            
    # Keep only fluid elements
    valid = np.setdiff1d(np.arange(mesh_full.n_elem), inside)
    conn_filtered = mesh_full.connectivity[valid]
    
    # Re-index nodes to be contiguous
    unique_nodes = np.unique(conn_filtered.ravel())
    node_map = {old: new for new, old in enumerate(unique_nodes)}
    conn_mapped = np.array([[node_map[n] for n in el] for el in conn_filtered])
    
    nodes_mapped = mesh_full.nodes[unique_nodes]
    
    return SolidMesh(element="hex8", nodes=nodes_mapped, connectivity=conn_mapped)

def main():
    # Parameters
    U = 0.01       # m/s
    a = 0.01       # m
    mu = 1.0       # Pa.s
    rho = 1000.0   # kg/m^3
    L = 0.2        # domain size [-0.1, 0.1]^3
    nx, ny, nz = 5, 5, 5  # coarse mesh for debugging
    
    # Penalty parameter (lambda)
    kappa = 100.0 * mu
    lam = kappa
    mu_lame = mu
    
    # Compute E and nu for solid_fem
    E = mu_lame * (3 * lam + 2 * mu_lame) / (lam + mu_lame)
    nu = lam / (2.0 * (lam + mu_lame))
    
    # Generate mesh
    print("Generating mesh...")
    mesh = generate_fluid_mesh(a, L, nx, ny, nz)
    print(f"Mesh: {mesh.n_elem} elements, {mesh.n_nodes} nodes, {mesh.n_dof} DOFs")
    
    # Material stiffness matrix
    from tensorphysics.solid_fem.material import isotropic_elasticity
    C = isotropic_elasticity(E, nu)
    print(f"C matrix:\n{C}")
    
    # Identify boundary nodes
    tol = 1e-6
    # Sphere surface nodes
    sphere_nodes = np.where(np.linalg.norm(mesh.nodes, axis=1) <= a + tol)[0]
    # Domain boundary nodes (walls)
    wall_nodes = np.where(np.any(np.abs(mesh.nodes) >= L/2 - tol, axis=1))[0]
    
    # Fixed DOFs: walls + sphere surface
    fixed_dofs = np.union1d(mesh.dofs_of_nodes(wall_nodes), mesh.dofs_of_nodes(sphere_nodes))
    
    # Fixed values: walls=0, sphere=U in z-direction
    fixed_vals = np.zeros(len(fixed_dofs))
    sphere_dofs_indices = np.where(np.isin(fixed_dofs, mesh.dofs_of_nodes(sphere_nodes, component=2)))[0]
    fixed_vals[sphere_dofs_indices] = U
    
    # Assemble stiffness matrix with full integration
    print("Assembling stiffness matrix (full 2x2x2 integration)...")
    K = assemble_stiffness(mesh, C, rule="2x2x2", formulation="full")
    print(f"K shape: {K.shape}, nnz: {K.nnz}, max: {K.max()}, min: {K.min()}")
    
    # Solve
    print("Solving linear system...")
    u = solve_dirichlet(K, np.zeros(mesh.n_dof), fixed_dofs, fixed_vals)
    
    print(f"Max displacement: {np.max(np.abs(u)):.6e}")
    print(f"Min displacement: {np.min(np.abs(u)):.6e}")
    print(f"u sample: {u[:10]}")
    
    # Check Kff conditioning
    n = mesh.n_dof
    fixed = np.asarray(fixed_dofs, dtype=int)
    free = np.setdiff1d(np.arange(n), fixed)
    Kff = K[free][:, free].tocsc()
    rhs = - K[free][:, fixed] @ fixed_vals
    print(f"Free DOFs: {len(free)}, Fixed DOFs: {len(fixed)}")
    print(f"RHS norm: {np.linalg.norm(rhs):.6e}")
    try:
        u_dense = np.linalg.solve(Kff.toarray(), rhs)
        print(f"Dense solve max: {np.max(np.abs(u_dense)):.6e}")
    except Exception as e:
        print(f"Dense solve failed: {e}")

if __name__ == "__main__":
    main()
