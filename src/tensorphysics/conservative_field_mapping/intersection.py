"""Floating-point convex cell intersection, without boolean mesh backends."""
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull


def intersection_volume(a, b):
    """Volume of the intersection of two convex vertex sets in 3D.

    Bounding boxes reject disjoint pairs only. Intersect the hull halfspaces
    by enumerating triples of planes; the feasible vertices define the hull
    of the intersection. Normalize axes before solving for numerical scale.
    Degenerate input hulls raise rather than silently returning a box volume.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite cell coordinates")
    if np.any(np.minimum(a.max(0), b.max(0)) <= np.maximum(a.min(0), b.min(0))):
        return 0.0
    lo = np.minimum(a.min(0), b.min(0))
    scale = np.maximum(a.max(0), b.max(0)) - lo
    ha = ConvexHull((a - lo) / scale)
    hb = ConvexHull((b - lo) / scale)
    planes = np.vstack((ha.equations, hb.equations))
    # Triangulated coplanar hull faces may repeat equations. Keeping them is
    # harmless; the small fixed-size cell problem does not require caching.
    idx = np.asarray(list(combinations(range(len(planes)), 3)))
    matrices = planes[idx, :3]
    good = np.abs(np.linalg.det(matrices)) > 64 * np.finfo(float).eps
    if not np.any(good):
        return 0.0
    points = np.linalg.solve(matrices[good], -planes[idx[good], 3, None])[..., 0]
    tol = 128 * np.finfo(float).eps
    points = points[np.all(points @ planes[:, :3].T + planes[:, 3] <= tol, axis=1)]
    if len(points) < 4 or np.linalg.matrix_rank(points - points[0], tol=tol) < 3:
        return 0.0
    volume = ConvexHull(points).volume
    if volume > min(ha.volume, hb.volume) + tol:
        raise ArithmeticError("intersection exceeds a parent cell volume")
    return float(volume * np.prod(scale))


def validate_box(vertices):
    """Reject unsupported non-box hexes instead of using a false AABB volume."""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.shape != (8, 3) or not np.isfinite(vertices).all():
        raise ValueError("invalid hex vertices")
    lo, hi = vertices.min(0), vertices.max(0)
    if np.any(hi <= lo):
        raise ValueError("degenerate hex")
    unit = (vertices - lo) / (hi - lo)
    corners = np.rint(unit)
    if not np.array_equal(unit, corners) or len(np.unique(corners, axis=0)) != 8:
        raise ValueError("only axis-aligned hexahedra are supported")
    return float(np.prod(hi - lo))
