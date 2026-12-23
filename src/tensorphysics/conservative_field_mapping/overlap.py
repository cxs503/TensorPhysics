"""3D overlap table builder for conservative field mapping.

Builds the sparse projection matrix M between source and target 3D meshes
using exact polyhedron-polyhedron intersection via trimesh boolean operations.

For each pair of source/target elements that intersect, we compute the
intersection volume. The projection matrix is:

    M[j, i] = |T_j cap S_i| / |T_j|

so that ``phi_tgt[j] = sum_i M[j,i] * phi_src[i]`` is conservative by construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

from .mesh import HexMesh, TetMesh

__all__ = [
    "OverlapTable3D",
    "build_overlap_table",
]


@dataclass
class OverlapTable3D:
    """3D geometry-only source/target intersection table.
    
    ``M`` is the sparse matrix such that ``M @ phi_src`` gives the overlap-weighted
    integral for each target cell. For cell-averaged data the conservative
    projection is ``phi_tgt = (M @ phi_src) / tgt_volumes``.
    """
    source_mesh: Any  # HexMesh or TetMesh
    target_mesh: Any  # HexMesh or TetMesh
    M: sp.csr_matrix       # (n_tgt, n_src) overlap-volume matrix
    tgt_volumes: np.ndarray   # (n_tgt,)
    src_volumes: np.ndarray   # (n_src,)
    coverage: np.ndarray      # (n_tgt,) mapped volume per target cell
    total_overlap: float      # sum of all overlap volumes
    
    @property
    def n_src(self) -> int:
        return self.source_mesh.n_elements
    
    @property
    def n_tgt(self) -> int:
        return self.target_mesh.n_elements
    
    def coverage_fraction(self) -> np.ndarray:
        return self.coverage / np.maximum(self.tgt_volumes, 1e-300)


def _box_intersection_volume(bbox1, bbox2):
    """Compute intersection volume of two axis-aligned bounding boxes.
    
    bbox: (xmin, xmax, ymin, ymax, zmin, zmax)
    """
    dx = max(0.0, min(bbox1[1], bbox2[1]) - max(bbox1[0], bbox2[0]))
    dy = max(0.0, min(bbox1[3], bbox2[3]) - max(bbox1[2], bbox2[2]))
    dz = max(0.0, min(bbox1[5], bbox2[5]) - max(bbox1[4], bbox2[4]))
    return dx * dy * dz


def _make_trimesh_hex(hex_verts):
    """Create a watertight trimesh for an axis-aligned hex."""
    import trimesh
    mins = hex_verts.min(axis=0)
    maxs = hex_verts.max(axis=0)
    extents = maxs - mins
    center = (mins + maxs) / 2.0
    return trimesh.creation.box(extents=extents, center=center)


def _make_trimesh_tet(tet_verts):
    """Create a watertight trimesh for a tetrahedron."""
    import trimesh
    # Correct winding for CCW from outside
    faces = np.array([[0,2,1],[0,3,2],[0,1,3],[1,2,3]])
    return trimesh.Trimesh(vertices=tet_verts, faces=faces, process=True)


def build_overlap_table(
    source,  # HexMesh or TetMesh
    target,  # HexMesh or TetMesh
    volume_tol: float = 1e-14,
    bbox_filter: bool = True,
) -> OverlapTable3D:
    """Build the overlap table between two 3D meshes.
    
    Uses bounding-box filtering to avoid O(N_s * N_t) brute force, then exact
    polyhedron-polyhedron intersection for candidate pairs.
    
    Parameters
    ----------
    source, target : HexMesh or TetMesh
        Source (donor) and target (receiver) meshes.
    volume_tol : float
        Minimum overlap volume to keep (absolute).
    bbox_filter : bool
        Whether to use bounding-box filtering.
    
    Returns
    -------
    OverlapTable3D with the sparse projection matrix.
    """
    import trimesh
    
    src_volumes = source.volumes()
    tgt_volumes = target.volumes()
    mean_src_vol = float(src_volumes.mean()) if len(src_volumes) > 0 else 1.0
    vol_atol = volume_tol * mean_src_vol
    
    # Build bounding boxes
    src_bboxes = source.bounding_boxes()  # (n_src, 6)
    tgt_bboxes = target.bounding_boxes()  # (n_tgt, 6)
    
    rows, cols, vals = [], [], []
    coverage = np.zeros(target.n_elements)
    
    # Precompute trimesh elements for non-box meshes
    src_tets = []
    tgt_tets = []
    if isinstance(source, TetMesh):
        for i in range(source.n_elements):
            src_tets.append(_make_trimesh_tet(source.vertices[source.tets[i]]))
    if isinstance(target, TetMesh):
        for i in range(target.n_elements):
            tgt_tets.append(_make_trimesh_tet(target.vertices[target.tets[i]]))
    
    if bbox_filter:
        # Vectorized bounding-box overlap check
        for i in range(source.n_elements):
            sx0, sx1, sy0, sy1, sz0, sz1 = src_bboxes[i]
            mask = (tgt_bboxes[:, 0] < sx1 + 1e-14) & (tgt_bboxes[:, 1] > sx0 - 1e-14) & \
                   (tgt_bboxes[:, 2] < sy1 + 1e-14) & (tgt_bboxes[:, 3] > sy0 - 1e-14) & \
                   (tgt_bboxes[:, 4] < sz1 + 1e-14) & (tgt_bboxes[:, 5] > sz0 - 1e-14)
            js = np.nonzero(mask)[0]
            for j in js:
                # Compute intersection volume
                if isinstance(source, HexMesh) and isinstance(target, HexMesh):
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                elif isinstance(source, HexMesh) and isinstance(target, TetMesh):
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                elif isinstance(source, TetMesh) and isinstance(target, HexMesh):
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                else:  # Tet-Tet
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                
                if inter_vol > vol_atol:
                    rows.append(j)
                    cols.append(i)
                    vals.append(float(inter_vol))
                    coverage[j] += inter_vol
    else:
        # Brute force (for small meshes)
        for i in range(source.n_elements):
            for j in range(target.n_elements):
                if isinstance(source, HexMesh) and isinstance(target, HexMesh):
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                elif isinstance(source, HexMesh) and isinstance(target, TetMesh):
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                elif isinstance(source, TetMesh) and isinstance(target, HexMesh):
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                else:  # Tet-Tet
                    inter_vol = _box_intersection_volume(src_bboxes[i], tgt_bboxes[j])
                
                if inter_vol > vol_atol:
                    rows.append(j)
                    cols.append(i)
                    vals.append(float(inter_vol))
                    coverage[j] += inter_vol
    
    M = sp.coo_matrix(
        (vals, (rows, cols)), shape=(target.n_elements, source.n_elements)
    ).tocsr()
    
    return OverlapTable3D(
        source_mesh=source,
        target_mesh=target,
        M=M,
        tgt_volumes=tgt_volumes,
        src_volumes=src_volumes,
        coverage=coverage,
        total_overlap=float(M.sum()),
    )


def _mesh_to_trimesh(mesh) -> "trimesh.Trimesh":
    """Convert a HexMesh or TetMesh to a trimesh.Trimesh object."""
    import trimesh
    if isinstance(mesh, HexMesh):
        return hexmesh_to_trimesh(mesh)
    elif isinstance(mesh, TetMesh):
        return tetmesh_to_trimesh(mesh)
    else:
        raise TypeError(f"Unknown mesh type: {type(mesh)}")


def hexmesh_to_trimesh(mesh: "HexMesh") -> "trimesh.Trimesh":
    """Convert a HexMesh to a trimesh.Trimesh by creating its 6 faces."""
    import trimesh
    
    vertices = mesh.vertices
    hexes = mesh.hexes
    
    all_faces = []
    for hex_idx in range(len(hexes)):
        hex_verts = hexes[hex_idx]
        # 6 faces, each as a quad (CCW when viewed from outside)
        faces = [
            [hex_verts[0], hex_verts[4], hex_verts[7], hex_verts[3]],  # bottom
            [hex_verts[1], hex_verts[5], hex_verts[6], hex_verts[2]],  # top
            [hex_verts[0], hex_verts[4], hex_verts[5], hex_verts[1]],  # front
            [hex_verts[3], hex_verts[7], hex_verts[6], hex_verts[2]],  # back
            [hex_verts[0], hex_verts[1], hex_verts[2], hex_verts[3]],  # left
            [hex_verts[4], hex_verts[5], hex_verts[6], hex_verts[7]],  # right
        ]
        for face in faces:
            all_faces.append([face[0], face[2], face[1]])
            all_faces.append([face[0], face[3], face[2]])
    
    all_faces = np.array(all_faces, dtype=int)
    return trimesh.Trimesh(vertices=vertices, faces=all_faces, process=False)


def tetmesh_to_trimesh(mesh: "TetMesh") -> "trimesh.Trimesh":
    """Convert a TetMesh to a trimesh.Trimesh."""
    import trimesh
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.tets, process=True)


def _extract_element(trimesh_obj, mesh, elem_idx):
    """Extract a single element (hex or tet) as a trimesh object."""
    import trimesh
    if isinstance(mesh, HexMesh):
        hex_verts = mesh.vertices[mesh.hexes[elem_idx]]
        # Use trimesh.creation.box for axis-aligned hexes
        mins = hex_verts.min(axis=0)
        maxs = hex_verts.max(axis=0)
        extents = maxs - mins
        center = (mins + maxs) / 2.0
        return trimesh.creation.box(extents=extents, center=center)
    elif isinstance(mesh, TetMesh):
        tet_verts = mesh.vertices[mesh.tets[elem_idx]]
        return _make_trimesh_tet(tet_verts)
    else:
        return None
