"""Conservative remapping operators for 3D meshes.

Three projection modes for scalar fields:

``"average"``     first-order overlap-volume weighting (conservative and monotone
                  by construction; the conservative baseline);
``"p1_recon"``    second-order reconstruction using source cell gradients
                  (consistent for linear fields, but may produce new extrema);
``"bounded"``     second-order reconstruction + Barth-Jespersen limiter +
                  conservative repair of the limiter defect.

All operators satisfy the algebraic conservation identity:

    sum_j phi_tgt[j] * |T_j| = sum_i phi_src[i] * |S_i|

up to machine precision (for the "average" mode) or up to the repair tolerance
(for the "bounded" mode).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .overlap import OverlapTable3D

__all__ = [
    "RemapResult3D",
    "remap_cell_average",
    "remap_p1_nodal",
    "conservation_report",
    "l2_error",
    "monotonicity_report",
    "symmetry_roundtrip",
]


# ---------------------------------------------------------------------------
# result container
# ---------------------------------------------------------------------------
@dataclass
class RemapResult3D:
    mode: str
    phi: np.ndarray          # (n_tgt,) target values
    coverage: np.ndarray     # (n_tgt,) mapped volume
    source_integral: float
    target_integral: float
    repair: dict = field(default_factory=dict)
    target_volume: float | None = None  # full receiver domain volume, not overlap

    @property
    def covered(self) -> np.ndarray:
        return self.coverage > 1e-300


# ---------------------------------------------------------------------------
# first-order: overlap-volume weighting (conservative baseline)
# ---------------------------------------------------------------------------
def remap_cell_average(
    table: OverlapTable3D,
    phi_src: np.ndarray,
) -> RemapResult3D:
    """Conservative projection of cell-averaged scalar field.

    ``phi_tgt[j] = sum_i |T_j cap S_i| * phi_src[i] / |T_j|``

    This is conservative by construction because the overlap volumes partition
    each source cell exactly (when the meshes cover the same domain).
    """
    phi_src = np.asarray(phi_src, dtype=float)
    num = table.M @ phi_src
    tgt_vols = table.tgt_volumes
    covered = table.coverage > 1e-300
    phi_tgt = np.zeros(table.n_tgt)
    phi_tgt[covered] = num[covered] / tgt_vols[covered]

    src_integral = float(phi_src @ table.src_volumes)
    tgt_integral = float((phi_tgt * tgt_vols * covered).sum())

    return RemapResult3D(
        mode="average",
        phi=phi_tgt,
        coverage=table.coverage,
        source_integral=src_integral,
        target_integral=tgt_integral,
        target_volume=float(tgt_vols.sum()),
    )


# ---------------------------------------------------------------------------
# second-order: P1 reconstruction with gradient
# ---------------------------------------------------------------------------
def _compute_cell_gradients_3d(mesh, phi_cell: np.ndarray) -> np.ndarray:
    """Least-squares gradient per cell from cell-centred values.

    For each cell, solve the overdetermined system:
        phi_N - phi_C = grad . (x_N - x_C)
    for all neighbours N of C, in the least-squares sense.
    """
    n = mesh.n_elements
    centroids = mesh.centroids()
    grad = np.zeros((n, 3))

    # Build cell adjacency from shared faces/edges
    # For simplicity, use a distance-based neighbour finding
    # (for structured grids, this is exact; for unstructured, it's approximate)
    cell_neighbours: dict[int, list[int]] = {e: [] for e in range(n)}
    
    # For hex meshes, neighbours share a face
    if hasattr(mesh, 'hexes'):
        from .mesh import HexMesh
        if isinstance(mesh, HexMesh):
            # Each hex has 6 neighbours (sharing a face)
            # For simplicity, find neighbours by shared vertices
            vertex_cells: dict[tuple, list[int]] = {}
            for e in range(n):
                for v in mesh.hexes[e]:
                    key = int(v)
                    vertex_cells.setdefault(key, []).append(e)
            
            for cells in vertex_cells.values():
                if len(cells) >= 2:
                    for i in range(len(cells)):
                        for j in range(i + 1, len(cells)):
                            if cells[i] not in cell_neighbours[cells[j]]:
                                cell_neighbours[cells[i]].append(cells[j])
                            if cells[j] not in cell_neighbours[cells[i]]:
                                cell_neighbours[cells[j]].append(cells[i])
    else:
        # For tet meshes, use distance-based neighbour finding
        from .mesh import TetMesh
        if isinstance(mesh, TetMesh):
            # Find neighbours by shared faces
            face_cells: dict[tuple, list[int]] = {}
            for e in range(n):
                for f in range(4):
                    face = tuple(sorted([mesh.tets[e, a] for a in range(4) if a != f]))
                    face_cells.setdefault(face, []).append(e)
            
            for cells in face_cells.values():
                if len(cells) == 2:
                    e1, e2 = cells
                    if e2 not in cell_neighbours[e1]:
                        cell_neighbours[e1].append(e2)
                    if e1 not in cell_neighbours[e2]:
                        cell_neighbours[e2].append(e1)

    for e in range(n):
        neighbours = cell_neighbours[e]
        if not neighbours:
            continue
        xc = centroids[e]
        phi_c = phi_cell[e]
        # Build least-squares system: A @ g = b
        dx = centroids[neighbours] - xc  # (k, 3)
        dphi = phi_cell[neighbours] - phi_c  # (k,)
        # Solve the rectangular system directly
        grad[e] = np.linalg.lstsq(dx, dphi, rcond=None)[0]

    return grad


def remap_p1_reconstruction(
    table: OverlapTable3D,
    phi_src: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Second-order reconstruction using source cell gradients.

    For each target cell centroid, evaluate the linear reconstruction from
    overlapping source cells, weighted by overlap volume.

    Returns (phi_tgt, info_dict).
    """
    phi_src = np.asarray(phi_src, dtype=float)
    grad = _compute_cell_gradients_3d(table.source_mesh, phi_src)
    src_centroids = table.source_mesh.centroids()
    tgt_centroids = table.target_mesh.centroids()

    num = np.zeros(table.n_tgt)
    den = np.zeros(table.n_tgt)

    # Build overlap element lists from the sparse matrix
    M_coo = table.M.tocoo()
    overlap_map: dict[int, list[tuple[int, float]]] = {}
    for r, c, v in zip(M_coo.row, M_coo.col, M_coo.data):
        overlap_map.setdefault(int(r), []).append((int(c), float(v)))

    for j in range(table.n_tgt):
        if j not in overlap_map:
            continue
        xj = tgt_centroids[j]
        w_sum = 0.0
        v_sum = 0.0
        for i, w in overlap_map[j]:
            dc = xj - src_centroids[i]
            val = phi_src[i] + np.dot(grad[i], dc)
            v_sum += w * val
            w_sum += w
        if w_sum > 1e-300:
            num[j] = v_sum
            den[j] = w_sum

    covered = den > 1e-300
    phi_tgt = np.zeros(table.n_tgt)
    phi_tgt[covered] = num[covered] / den[covered]

    info = {"n_reconstructed": int(covered.sum())}
    return phi_tgt, info


def _barth_jespersen_3d(
    phi_avg: np.ndarray,
    phi_lin: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell limiting factor psi in [0,1] that keeps the value in bounds."""
    d = phi_lin - phi_avg
    psi = np.ones_like(phi_avg)
    up = d > 0.0
    dn = d < 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        psi_up = np.where(up & (np.abs(d) > 1e-300), (hi - phi_avg) / d, 1.0)
        psi_dn = np.where(dn & (np.abs(d) > 1e-300), (lo - phi_avg) / d, 1.0)
    psi[up] = np.minimum(psi[up], psi_up[up])
    psi[dn] = np.minimum(psi[dn], psi_dn[dn])
    psi = np.clip(psi, 0.0, 1.0)
    return psi, psi < 1.0 - 1e-15


def _conservative_repair_3d(
    phi: np.ndarray,
    vol: np.ndarray,
    target_integral: float,
    lo: np.ndarray,
    hi: np.ndarray,
    max_iter: int = 200,
    rtol: float = 1e-14,
) -> tuple[np.ndarray, dict]:
    """Remove integral defect without leaving [lo, hi]."""
    phi = np.array(phi, dtype=float, copy=True)
    vol = np.asarray(vol, dtype=float)
    scale = max(abs(target_integral), 1e-300)
    r0 = float(phi @ vol) - target_integral
    it = 0
    for it in range(1, max_iter + 1):
        resid = float(phi @ vol) - target_integral
        if abs(resid) <= rtol * scale:
            break
        need = -resid
        sgn = 1.0 if need > 0.0 else -1.0
        slack = np.where(sgn > 0.0, np.maximum(hi - phi, 0.0), np.maximum(phi - lo, 0.0))
        weights = slack * vol
        capacity = float(weights.sum())
        if capacity <= 0.0:
            break
        beta = min(1.0, abs(need) / capacity)
        phi = phi + sgn * beta * slack
        if beta >= 1.0:
            break
    resid_after = float(phi @ vol) - target_integral
    info = {
        "residual_before": r0,
        "residual_after": resid_after,
        "rel_residual_before": abs(r0) / scale,
        "rel_residual_after": abs(resid_after) / scale,
        "iterations": int(it),
        "feasible": bool(abs(resid_after) <= max(rtol * scale, 1e-12 * scale)),
    }
    return phi, info


def remap_p1_nodal(
    table: OverlapTable3D,
    phi_src: np.ndarray,
    mode: str = "bounded",
    repair: bool = True,
) -> RemapResult3D:
    """Remap a cell-averaged scalar field with optional second-order reconstruction.

    Parameters
    ----------
    table : OverlapTable3D
        Geometric overlap between source and target meshes.
    phi_src : (n_src,) array
        Cell-averaged source field.
    mode : str
        ``"average"``: first-order overlap weighting.
        ``"p1_recon"``: second-order reconstruction, no limiter.
        ``"bounded"``: second-order + Barth-Jespersen limiter + repair.
    repair : bool
        Whether to apply conservative repair after limiting (only for "bounded").
    """
    phi_src = np.asarray(phi_src, dtype=float)
    src_integral = float(phi_src @ table.src_volumes)

    if mode == "average":
        result = remap_cell_average(table, phi_src)
        result.mode = "average"
        return result

    # Compute bounds from overlapping source cells
    M_coo = table.M.tocoo()
    lo = np.full(table.n_tgt, np.inf)
    hi = np.full(table.n_tgt, -np.inf)
    for r, c, v in zip(M_coo.row, M_coo.col, M_coo.data):
        r, c = int(r), int(c)
        lo[r] = min(lo[r], phi_src[c])
        hi[r] = max(hi[r], phi_src[c])
    lo = np.where(np.isfinite(lo), lo, 0.0)
    hi = np.where(np.isfinite(hi), hi, 0.0)

    phi_avg = np.zeros(table.n_tgt)
    covered = table.coverage > 1e-300
    phi_avg[covered] = (table.M @ phi_src)[covered] / table.tgt_volumes[covered]

    if mode == "p1_recon":
        phi_lin, info = remap_p1_reconstruction(table, phi_src)
        phi_tgt = phi_lin
        repair_info = {}
    elif mode == "bounded":
        phi_lin, info = remap_p1_reconstruction(table, phi_src)
        psi, limited = _barth_jespersen_3d(phi_avg, phi_lin, lo, hi)
        phi_tgt = phi_avg + psi * (phi_lin - phi_avg)
        repair_info = {"n_limited_cells": int(np.count_nonzero(limited)),
                       "min_psi": float(psi.min())}
        if repair:
            phi_tgt, rep_info = _conservative_repair_3d(
                phi_tgt, table.tgt_volumes, src_integral, lo, hi)
            repair_info["repair"] = rep_info
    else:
        raise ValueError(f"unknown mode {mode!r}")

    tgt_integral = float((phi_tgt * table.tgt_volumes * covered).sum())

    return RemapResult3D(
        mode=mode,
        phi=phi_tgt,
        coverage=table.coverage,
        source_integral=src_integral,
        target_integral=tgt_integral,
        repair=repair_info,
        target_volume=float(table.tgt_volumes.sum()),
    )


# ---------------------------------------------------------------------------
# utility functions
# ---------------------------------------------------------------------------
def conservation_report(result: RemapResult3D) -> dict:
    """Compute conservation metrics and target-volume coverage; unknown is None."""
    src_int = result.source_integral
    tgt_int = result.target_integral
    abs_defect = abs(src_int - tgt_int)
    scale = max(abs(src_int), 1e-300)
    volume = result.target_volume
    fraction = (float(result.coverage.sum() / volume)
                if volume is not None and np.isfinite(volume) and volume > 0
                else None)
    return {
        "source_integral": src_int,
        "target_integral": tgt_int,
        "abs_defect": abs_defect,
        "rel_defect": abs_defect / scale,
        "covered_fraction": fraction,
    }


def l2_error(table: OverlapTable3D, phi_tgt: np.ndarray, phi_ref: np.ndarray) -> dict:
    """Compute L2 error between target and reference fields."""
    covered = table.coverage > 1e-300
    vol = table.tgt_volumes
    
    # Interpolate reference to target centroids if needed
    if phi_ref.shape == table.source_mesh.centroids().shape:
        # Reference is on source centroids, need to interpolate
        # For simplicity, use nearest neighbour
        from scipy.spatial import cKDTree
        src_centroids = table.source_mesh.centroids()
        tgt_centroids = table.target_mesh.centroids()
        tree = cKDTree(src_centroids)
        _, indices = tree.query(tgt_centroids)
        phi_ref_at_tgt = phi_ref[indices]
    else:
        phi_ref_at_tgt = phi_ref
    
    diff = phi_tgt - phi_ref_at_tgt
    l2_abs = float(np.sqrt((diff[covered] ** 2 * vol[covered]).sum()))
    l2_ref = float(np.sqrt((phi_ref_at_tgt[covered] ** 2 * vol[covered]).sum()))
    l2_rel = l2_abs / max(l2_ref, 1e-300)
    
    return {
        "l2_abs": l2_abs,
        "l2_rel": l2_rel,
        "n_covered": int(covered.sum()),
    }


def monotonicity_report(table: OverlapTable3D, phi_src: np.ndarray, result: RemapResult3D) -> dict:
    """Check monotonicity (no new extrema) of the remapped field."""
    covered = result.covered
    phi_tgt = result.phi
    
    # Compute bounds from overlapping source cells
    M_coo = table.M.tocoo()
    lo = np.full(table.n_tgt, np.inf)
    hi = np.full(table.n_tgt, -np.inf)
    for r, c, v in zip(M_coo.row, M_coo.col, M_coo.data):
        r, c = int(r), int(c)
        lo[r] = min(lo[r], phi_src[c])
        hi[r] = max(hi[r], phi_src[c])
    
    overshoot = float((phi_tgt[covered] > hi[covered] + 1e-14).sum())
    undershoot = float((phi_tgt[covered] < lo[covered] - 1e-14).sum())
    
    return {
        "overshoot": overshoot,
        "undershoot": undershoot,
        "n_cells_above_max": overshoot,
        "n_cells_below_min": undershoot,
    }


def symmetry_roundtrip(
    table_ab: OverlapTable3D,
    table_ba: OverlapTable3D,
    phi_a: np.ndarray,
) -> dict:
    """A -> B -> A roundtrip: integral preserved, field shape close."""
    # A -> B
    res_ab = remap_cell_average(table_ab, phi_a)
    # B -> A
    res_ba = remap_cell_average(table_ba, res_ab.phi)
    
    # Compute metrics
    src_integral = float(phi_a @ table_ab.src_volumes)
    roundtrip_integral = float(res_ba.phi @ table_ab.src_volumes)
    integral_rel_error = abs(src_integral - roundtrip_integral) / max(abs(src_integral), 1e-300)
    
    # L2 error of roundtrip vs original
    diff = res_ba.phi - phi_a
    l2_abs = float(np.sqrt((diff ** 2 * table_ab.src_volumes).sum()))
    l2_ref = float(np.sqrt((phi_a ** 2 * table_ab.src_volumes).sum()))
    l2_rel = l2_abs / max(l2_ref, 1e-300)
    
    return {
        "integral_rel_error": integral_rel_error,
        "l2_abs": l2_abs,
        "l2_rel": l2_rel,
        "source_integral": src_integral,
        "roundtrip_integral": roundtrip_integral,
    }
