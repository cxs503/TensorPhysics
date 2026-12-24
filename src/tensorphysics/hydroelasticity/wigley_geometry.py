"""
Wigley ship geometry definition.

The Wigley ship hull is defined by the analytical equation:
    z = T * [1 - (2x/L)^2 - (y/B)^2]

where:
    L: Length between perpendiculars
    B: Beam (width)
    T: Draft
    x: Longitudinal coordinate (-L/2 to L/2)
    y: Transverse coordinate (-B/2 to B/2)
    z: Vertical coordinate (0 to T)
"""

import numpy as np
import capytaine as cpt


def wigley_hull(L: float = 1.0, B: float = 0.16, T: float = 0.08, resolution: int = 20) -> cpt.FloatingBody:
    """
    Create a Wigley ship hull mesh using Capytaine.

    Parameters:
        L: Length between perpendiculars (m)
        B: Beam (width) (m)
        T: Draft (m)
        resolution: Number of panels in x and y directions

    Returns:
        cpt.FloatingBody: The Wigley ship hull mesh
    """
    # Create mesh using Capytaine's built-in Wigley hull generator if available
    # Otherwise, create manually
    try:
        # Capytaine has a built-in Wigley hull
        hull = cpt.FloatingBody(cpt.mesh_sphere(radius=1, resolution=(10, 10)), name="wigley_hull")
        # This is a placeholder - we need to create a proper Wigley hull
        # For now, we'll use a simplified approach
        hull = _create_wigley_mesh_manual(L, B, T, resolution)
    except Exception as e:
        # Fallback to manual mesh creation
        hull = _create_wigley_mesh_manual(L, B, T, resolution)
    
    return hull


def _create_wigley_mesh_manual(L: float, B: float, T: float, resolution: int) -> cpt.FloatingBody:
    """
    Manually create Wigley ship hull mesh.
    
    Parameters:
        L: Length between perpendiculars (m)
        B: Beam (width) (m)
        T: Draft (m)
        resolution: Number of panels in x and y directions

    Returns:
        cpt.FloatingBody: The Wigley ship hull mesh
    """
    # Create grid points
    x = np.linspace(-L/2, L/2, resolution)
    y = np.linspace(-B/2, B/2, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Calculate z coordinates using Wigley equation
    Z = T * (1 - (2*X/L)**2 - (Y/B)**2)
    
    # Only keep points above the waterline (z >= 0)
    mask = Z >= 0
    
    # Create nodes and faces
    nodes = []
    face_map = {}  # Map from (i, j) to node index
    node_idx = 0
    
    for i in range(resolution):
        for j in range(resolution):
            if mask[i, j]:
                face_map[(i, j)] = node_idx
                nodes.append([X[i, j], Y[i, j], Z[i, j]])
                node_idx += 1
    
    # Create faces
    faces = []
    for i in range(resolution-1):
        for j in range(resolution-1):
            if (i, j) in face_map and (i+1, j) in face_map and (i, j+1) in face_map and (i+1, j+1) in face_map:
                idx1 = face_map[(i, j)]
                idx2 = face_map[(i+1, j)]
                idx3 = face_map[(i+1, j+1)]
                idx4 = face_map[(i, j+1)]
                faces.append([idx1, idx2, idx3, idx4])
    
    # Create Capytaine body
    nodes = np.array(nodes)
    faces = np.array(faces)
    
    # Create mesh
    mesh = cpt.Mesh(nodes, faces, name="wigley_hull")
    hull = cpt.FloatingBody(mesh, name="wigley_hull")
    
    return hull


def get_wigley_dimensions() -> dict:
    """
    Get standard Wigley ship dimensions for verification.
    
    Returns:
        dict: Dictionary containing ship dimensions
    """
    return {
        "L": 1.0,  # Length (m)
        "B": 0.16,  # Beam (m)
        "T": 0.08,  # Draft (m)
        "Cb": 0.5,  # Block coefficient (approximate for Wigley)
    }
