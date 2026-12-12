#!/usr/bin/env python3
"""Debug BCs."""
import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from tensorphysics.solid_fem.mesh import box_mesh

a, L, nx, ny, nz = 0.01, 0.2, 5, 5, 5
mesh_full = box_mesh(dims=(nx, ny, nz), lengths=(L, L, L), origin=(-L/2, -L/2, -L/2))

inside = []
for e in range(mesh_full.n_elem):
    coords = mesh_full.element_coords(e)
    centroid = coords.mean(axis=0)
    if np.linalg.norm(centroid) < a:
        inside.append(e)
        
valid = np.setdiff1d(np.arange(mesh_full.n_elem), inside)
conn_filtered = mesh_full.connectivity[valid]
unique_nodes = np.unique(conn_filtered.ravel())
node_map = {old: new for new, old in enumerate(unique_nodes)}
conn_mapped = np.array([[node_map[n] for n in el] for el in conn_filtered])
nodes_mapped = mesh_full.nodes[unique_nodes]

print(f"Total nodes: {len(nodes_mapped)}")
print(f"Sphere nodes (r<=a): {np.where(np.linalg.norm(nodes_mapped, axis=1) <= a + 1e-6)[0]}")
print(f"Wall nodes (|x|>=L/2): {np.where(np.any(np.abs(nodes_mapped) >= L/2 - 1e-6, axis=1))[0]}")

# Check connectivity of sphere nodes
sphere_nodes = np.where(np.linalg.norm(nodes_mapped, axis=1) <= a + 1e-6)[0]
print(f"Sphere nodes count: {len(sphere_nodes)}")
if len(sphere_nodes) > 0:
    print(f"Sphere node coords:\n{nodes_mapped[sphere_nodes]}")
    # Find elements connected to sphere nodes
    elem_indices = np.where(np.isin(conn_mapped.ravel(), sphere_nodes))[0] // 8
    print(f"Elements connected to sphere: {elem_indices}")
    print(f"Element coords for first sphere element:\n{nodes_mapped[conn_mapped[elem_indices[0]]]}")
