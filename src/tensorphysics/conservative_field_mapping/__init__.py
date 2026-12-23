"""3D conservative field mapping between arbitrary hex/tet meshes.

This module implements a supermesh-based conservative mapping operator
M: φ_s → φ_t between source and target 3D meshes (hexahedral or tetrahedral),
satisfying the discrete conservation identity:

    sum_j phi_t[j] * V_t[j] = sum_i phi_s[i] * V_s[i]

up to machine precision (for the "average" mode) or up to the repair tolerance
(for the "bounded" mode).

The overlap table is built by exact polyhedron-polyhedron intersection using
trimesh boolean operations (manifold3d backend), and the projection matrix is
constructed so that global conservation is an algebraic identity.

Usage
-----
>>> from tensorphysics.conservative_field_mapping import (
...     HexMesh, TetMesh, build_overlap_table, remap_cell_average
... )
>>> src = HexMesh.uniform_grid((10, 10, 10), domain=(0, 0, 0, 1, 1, 1))
>>> tgt = TetMesh.random_points(5000, domain=(0, 0, 0, 1, 1, 1))
>>> table = build_overlap_table(src, tgt)
>>> phi_src = np.sin(np.pi * src.centroids()[:, 0]) * ...
>>> result = remap_cell_average(table, phi_src)

Campaign node: P364W3-N04 (supermesh conservative field mapping).
"""
from __future__ import annotations

import importlib

__all__ = [
    "HexMesh",
    "TetMesh",
    "OverlapTable3D",
    "build_overlap_table",
    "RemapResult3D",
    "remap_cell_average",
    "remap_p1_nodal",
    "conservation_report",
    "l2_error",
    "symmetry_roundtrip",
    "run_acceptance",
]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(name)
