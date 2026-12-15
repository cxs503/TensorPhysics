"""Vectorized SRI assembly for the structured spherical hex8 mesh.

The reference kernel (:mod:`tensorphysics.solid_fem.element`) assembles one
element at a time with Python loops over nodes and Gauss points, which costs
~11 ms/element.  For the Stokes-past-a-sphere benchmark the mesh is a
structured spherical grid, so the per-element kinematics can be evaluated for
*all* Gauss points at once with numpy broadcasting, cutting the cost to
~0.3 ms/element (a ~30x speedup) while producing the *same* SRI stiffness
(deviatoric part with the full 2x2x2 rule, volumetric part with the 1-point
rule).

This module is a fast path used by the benchmark only; it does not alter the
reference kernel.  :func:`verify_against_reference` checks the two agree to
machine precision on a small mesh.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.sparse import csr_matrix

if __package__:
    from .fast_shape import GAUSS_1PT, GAUSS_2X2X2, hex8_shape_batch, inv3_batch
else:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from fast_shape import GAUSS_1PT, GAUSS_2X2X2, hex8_shape_batch, inv3_batch

__all__ = ["assemble_sri_fast", "verify_against_reference"]


def _b_matrix(dn_dx: np.ndarray) -> np.ndarray:
    """Strain-displacement matrix for one Gauss point.

    ``dn_dx`` has shape (3, n_nodes) with rows d/dx, d/dy, d/dz.  Returns a
    (6, 3*n_nodes) matrix in the Voigt layout used by the reference kernel
    ``[exx, eyy, ezz, gxy, gyz, gxz]``.
    """
    nn = dn_dx.shape[1]
    B = np.zeros((6, 3 * nn))
    bx, by, bz = dn_dx[0], dn_dx[1], dn_dx[2]
    B[0, 0::3] = bx
    B[1, 1::3] = by
    B[2, 2::3] = bz
    B[3, 0::3] = by
    B[3, 1::3] = bx
    B[4, 1::3] = bz
    B[4, 2::3] = by
    B[5, 0::3] = bz
    B[5, 2::3] = bx
    return B


def _element_ke_sri(coords: np.ndarray, C_dev: np.ndarray, C_bulk: np.ndarray) -> np.ndarray:
    """SRI element stiffness for one hex8 element (vectorized over Gauss pts).

    ``coords`` has shape (8, 3).  Returns a (24, 24) matrix identical to
    :func:`tensorphysics.solid_fem.element.element_stiffness` with
    ``formulation="sri"``.
    """
    ke = np.zeros((24, 24))
    # deviatoric part: full 2x2x2 rule
    pts, wts = GAUSS_2X2X2
    _N, dN = hex8_shape_batch(pts)
    J = np.einsum("gia,aj->gij", dN, coords)
    Jinv = inv3_batch(J)
    dNdx = np.einsum("gij,gja->gia", Jinv, dN)
    dv = wts * np.linalg.det(J)
    for g in range(pts.shape[0]):
        B = _b_matrix(dNdx[g])
        ke += dv[g] * (B.T @ C_dev @ B)
    # volumetric part: 1-point rule
    pts1, wts1 = GAUSS_1PT
    _N1, dN1 = hex8_shape_batch(pts1)
    J1 = np.einsum("gia,aj->gij", dN1, coords)
    Jinv1 = inv3_batch(J1)
    dNdx1 = np.einsum("gij,gja->gia", Jinv1, dN1)
    dv1 = wts1 * np.linalg.det(J1)
    for g in range(pts1.shape[0]):
        B = _b_matrix(dNdx1[g])
        ke += dv1[g] * (B.T @ C_bulk @ B)
    return 0.5 * (ke + ke.T)


def assemble_sri_fast(mesh, C: np.ndarray) -> csr_matrix:
    """Assemble the global SRI stiffness for a hex8 mesh (fast path)."""
    if mesh.element != "hex8":
        raise ValueError("assemble_sri_fast supports hex8 only")
    m = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    bulk_modulus = float(m @ C @ m) / 9.0
    C_bulk = bulk_modulus * np.outer(m, m)
    C_dev = C - C_bulk

    n = mesh.n_dof
    conn = mesh.connectivity
    nodes = mesh.nodes
    ne = mesh.n_elem
    # COO assembly: 576 (row, col, val) triples per element, summed on
    # duplicate elimination.  Far faster than the lil scatter.
    row = np.empty(ne * 576, dtype=np.int64)
    col = np.empty(ne * 576, dtype=np.int64)
    val = np.empty(ne * 576, dtype=float)
    dofs_all = np.empty((ne, 24), dtype=np.int64)
    for e in range(ne):
        el = conn[e]
        dofs_all[e] = np.repeat(3 * el, 3) + np.tile([0, 1, 2], 8)
        ke = _element_ke_sri(nodes[el], C_dev, C_bulk)
        sl = slice(e * 576, (e + 1) * 576)
        val[sl] = ke.ravel()
    row[:] = np.repeat(dofs_all, 24, axis=1).ravel()
    col[:] = np.tile(dofs_all, (1, 24)).ravel()
    from scipy.sparse import coo_matrix
    K = coo_matrix((val, (row, col)), shape=(n, n))
    K.sum_duplicates()
    return K.tocsr()


def verify_against_reference(mesh, C: np.ndarray) -> float:
    """Max relative abs difference between fast and reference SRI assembly."""
    from tensorphysics.solid_fem.solver import assemble_stiffness
    from tensorphysics.solid_fem.shape import default_rule

    K_fast = assemble_sri_fast(mesh, C)
    K_ref = assemble_stiffness(mesh, C, rule=default_rule(mesh.element), formulation="sri")
    d = np.abs(K_fast - K_ref).toarray()
    scale = max(float(np.abs(K_ref.toarray()).max()), 1e-30)
    return float(d.max() / scale)


def _element_ke_bbar(coords, C):
    """B-bar (mean-dilatation) element stiffness, vectorized over Gauss pts."""
    pts, wts = GAUSS_2X2X2
    _N, dN = hex8_shape_batch(pts)
    J = np.einsum("gia,aj->gij", dN, coords)
    Jinv = inv3_batch(J)
    dNdx = np.einsum("gij,gja->gia", Jinv, dN)
    dv = wts * np.linalg.det(J)
    V = float(dv.sum())
    # B at all gauss points
    Bs = np.stack([_b_matrix(dNdx[g]) for g in range(pts.shape[0])])  # (ngp,6,24)
    # dilatational row (trace of strain) per gauss point
    Bv = Bs[:, 0, :] + Bs[:, 1, :] + Bs[:, 2, :]  # (ngp,24)
    Bv_bar = np.sum((dv / V)[:, None] * Bv, axis=0)  # (24,)
    ke = np.zeros((24, 24))
    for g in range(pts.shape[0]):
        B = Bs[g].copy()
        for r in range(3):
            B[r, :] = Bs[g, r, :] - Bv[g] / 3.0 + Bv_bar / 3.0
        ke += dv[g] * (B.T @ C @ B)
    return 0.5 * (ke + ke.T)


def assemble_bbar_fast(mesh, C):
    """Assemble the global B-bar stiffness for a hex8 mesh (fast path)."""
    if mesh.element != "hex8":
        raise ValueError("assemble_bbar_fast supports hex8 only")
    n = mesh.n_dof
    conn = mesh.connectivity
    nodes = mesh.nodes
    ne = mesh.n_elem
    row = np.empty(ne * 576, dtype=np.int64)
    col = np.empty(ne * 576, dtype=np.int64)
    val = np.empty(ne * 576, dtype=float)
    dofs_all = np.empty((ne, 24), dtype=np.int64)
    for e in range(ne):
        el = conn[e]
        dofs_all[e] = np.repeat(3 * el, 3) + np.tile([0, 1, 2], 8)
        ke = _element_ke_bbar(nodes[el], C)
        val[e * 576:(e + 1) * 576] = ke.ravel()
    row[:] = np.repeat(dofs_all, 24, axis=1).ravel()
    col[:] = np.tile(dofs_all, (1, 24)).ravel()
    from scipy.sparse import coo_matrix
    K = coo_matrix((val, (row, col)), shape=(n, n))
    K.sum_duplicates()
    return K.tocsr()
