"""Rigid-walled rectangular acoustic cavity: FEM (hex8) eigenmode solver.

Solves the acoustic pressure Helmholtz eigenproblem

    div( (1/rho) grad p ) + (omega^2 / (rho c^2)) p = 0   in Omega
    dp/dn = 0                                             on the boundary (rigid walls)

whose weak form (Neumann boundary integral vanishes for rigid walls) gives the
generalised eigenvalue problem

    K phi = lambda M phi,   K_IJ = int grad(N_I) . grad(N_J) dV,
                            M_IJ = int N_I N_J dV,
    lambda = omega^2 / c^2,  f = omega / (2 pi) = c sqrt(lambda) / (2 pi).

The constant pressure field is a zero-frequency (static) nullspace mode of
``K`` and is filtered out.  Because all boundaries are natural (Neumann),
no DOF is constrained; the eigensolver uses shift-invert around a small
negative shift so that ``K - sigma M = K + |sigma| M`` is symmetric positive
definite (Cholesky-factorable).

Element technology is reused from :mod:`tensorphysics.solid_fem`: the Hex8
trilinear shape functions (:func:`solid_fem.shape.hex8_shape`), the 2x2x2
Gauss rule (:func:`solid_fem.shape.gauss_rule`) and the structured box mesh
(:func:`solid_fem.mesh.box_mesh`).  Only the (scalar pressure, 1 DOF/node)
acoustic assembly differs from the 3-D solid formulation.

Closed-form reference (Neumann walls, cosines):

    f_mnp = (c / 2) * sqrt( (m/Lx)^2 + (n/Ly)^2 + (p/Lz)^2 ),  m,n,p >= 0
"""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from ..solid_fem.mesh import box_mesh
from ..solid_fem.shape import gauss_rule, hex8_shape

__all__ = [
    "exact_cavity_frequency",
    "exact_cavity_modes",
    "assemble_acoustic_hex8",
    "identify_mode_indices",
    "solve_acoustic_cavity",
]


def exact_cavity_frequency(
    c: float,
    m: int,
    n: int,
    p: int,
    Lx: float,
    Ly: float,
    Lz: float,
) -> float:
    """Exact eigenfrequency ``f_mnp`` [Hz] of a rigid rectangular cavity.

    ``f_mnp = (c/2) * sqrt((m/Lx)^2 + (n/Ly)^2 + (p/Lz)^2)``.
    """
    return 0.5 * float(c) * float(
        np.sqrt((m / Lx) ** 2 + (n / Ly) ** 2 + (p / Lz) ** 2)
    )


def exact_cavity_modes(
    c: float,
    Lx: float,
    Ly: float,
    Lz: float,
    n_modes: int,
    mmax: int = 4,
    nmax: int = 4,
    pmax: int = 3,
) -> list[dict]:
    """Lowest ``n_modes`` exact eigenpairs (counting multiplicity).

    Enumerates cosine mode indices ``(m, n, p) != (0, 0, 0)`` over the box
    ``[0, mmax] x [0, nmax] x [0, pmax]`` and returns the lowest frequencies
    sorted ascending.  Degenerate modes (e.g. ``(0,1,0)`` and ``(2,0,0)`` for
    ``Lx = 2 Ly``) are returned as separate entries.
    """
    entries = []
    for m, n, p in product(range(mmax + 1), range(nmax + 1), range(pmax + 1)):
        if (m, n, p) == (0, 0, 0):
            continue
        entries.append(
            {
                "m": m,
                "n": n,
                "p": p,
                "frequency_hz": exact_cavity_frequency(c, m, n, p, Lx, Ly, Lz),
            }
        )
    entries.sort(key=lambda d: (round(d["frequency_hz"], 9), d["m"], d["n"], d["p"]))
    return entries[:n_modes]


def assemble_acoustic_hex8(mesh) -> tuple:
    """Assemble the acoustic stiffness and consistent mass matrices.

    Parameters
    ----------
    mesh : solid_fem.mesh.SolidMesh
        Structured Hex8 box mesh (``mesh.nodes``, ``mesh.connectivity``).

    Returns
    -------
    K, M : scipy.sparse.csc_matrix
        Scalar pressure stiffness ``int grad N . grad N dV`` and consistent
        mass ``int N N^T dV``, one DOF per node.
    """
    if mesh.element != "hex8":
        raise ValueError(f"acoustic hex8 assembly requires hex8 mesh, got {mesh.element!r}")

    nodes = mesh.nodes
    conn = mesh.connectivity
    n_nodes = nodes.shape[0]
    pts, wts = gauss_rule(2)  # 2x2x2 full integration for Hex8
    n_gp = pts.shape[0]

    rows = []
    cols = []
    kvals = []
    mvals = []

    # Precompute shape functions and natural derivatives at all Gauss points.
    shapes = [hex8_shape(*pt) for pt in pts]
    elems = conn.shape[0]
    for e in range(elems):
        el_nodes = conn[e]
        coords = nodes[el_nodes]  # (8, 3)
        Ke = np.zeros((8, 8))
        Me = np.zeros((8, 8))
        for gp in range(n_gp):
            N, dN_dxi = shapes[gp]
            J = dN_dxi @ coords  # (3, 3) = d(xi,eta,zeta)/d(x,y,z) inverse-like
            detJ = np.linalg.det(J)
            if detJ <= 0.0:
                raise ValueError(f"element {e} has non-positive Jacobian {detJ}")
            dN_dx = np.linalg.solve(J, dN_dxi)  # (3, 8)
            w = wts[gp] * detJ
            Ke += w * (dN_dx.T @ dN_dx)
            Me += w * np.outer(N, N)
        dofs = el_nodes
        rr = np.repeat(dofs, 8)
        cc = np.tile(dofs, 8)
        rows.append(rr)
        cols.append(cc)
        kvals.append(Ke.ravel())
        mvals.append(Me.ravel())

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    K = coo_matrix(
        (np.concatenate(kvals), (rows, cols)), shape=(n_nodes, n_nodes)
    ).tocsc()
    M = coo_matrix(
        (np.concatenate(mvals), (rows, cols)), shape=(n_nodes, n_nodes)
    ).tocsc()
    return K, M


def _trapezoid_weights(axes: list[np.ndarray]) -> np.ndarray:
    """3-D tensor trapezoid quadrature weights on a structured node grid."""
    w1 = []
    for a in axes:
        a = np.asarray(a, dtype=float)
        w = np.zeros_like(a)
        h = np.diff(a)
        w[:-1] += 0.5 * h
        w[1:] += 0.5 * h
        w1.append(w)
    return w1


def identify_mode_indices(
    mesh,
    phi: np.ndarray,
    Lx: float,
    Ly: float,
    Lz: float,
    mmax: int = 4,
    nmax: int = 4,
    pmax: int = 3,
) -> tuple[int, int, int, float]:
    """Identify the ``(m, n, p)`` cosine mode most correlated with ``phi``.

    Projects the nodal pressure eigenvector onto the orthonormal cosine basis
    ``cos(k_x x) cos(k_y y) cos(k_z z)`` using tensor trapezoid integration
    (exact for the cosine modes on a uniform grid) and returns the index
    triple of the largest projection together with that projection magnitude.
    """
    nodes = mesh.nodes
    axes = [np.unique(nodes[:, d]) for d in range(3)]
    wx, wy, wz = _trapezoid_weights(axes)
    # map node coordinates to grid indices
    ix = np.searchsorted(axes[0], np.round(nodes[:, 0], 12))
    iy = np.searchsorted(axes[1], np.round(nodes[:, 1], 12))
    iz = np.searchsorted(axes[2], np.round(nodes[:, 2], 12))
    w = wx[ix] * wy[iy] * wz[iz]

    vol = Lx * Ly * Lz

    def basis_norm(idx_max: int):
        return 0.5 if idx_max > 0 else 1.0

    norm_phi = float(np.sqrt(np.sum(w * phi**2)))
    if norm_phi < 1e-30:
        return 0, 0, 0, 0.0

    best = (0, 0, 0, 0.0)
    for m, n, p in product(range(mmax + 1), range(nmax + 1), range(pmax + 1)):
        if (m, n, p) == (0, 0, 0):
            continue
        basis = (
            np.cos(m * np.pi * nodes[:, 0] / Lx)
            * np.cos(n * np.pi * nodes[:, 1] / Ly)
            * np.cos(p * np.pi * nodes[:, 2] / Lz)
        )
        nb = np.sqrt(
            basis_norm(m) * basis_norm(n) * basis_norm(p) * vol
        )
        coeff = float(np.sum(w * phi * basis) / (nb * norm_phi))
        if abs(coeff) > abs(best[3]):
            best = (m, n, p, coeff)
    return best


def solve_acoustic_cavity(
    Lx: float = 1.0,
    Ly: float = 0.5,
    Lz: float = 0.25,
    c: float = 343.0,
    n_elem: tuple[int, int, int] = (10, 5, 2),
    n_modes: int = 5,
    rho: float = 1000.0,
    return_fields: bool = False,
) -> dict:
    """Compute the lowest ``n_modes`` eigenfrequencies of a rigid box cavity.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Cavity dimensions [m].
    c : float
        Speed of sound [m/s].
    n_elem : (int, int, int)
        Element subdivision along x, y, z (Hex8).
    n_modes : int
        Number of non-static eigenpairs returned.
    rho : float
        Fluid density [kg/m^3]; only used for the physical mass matrix check
        (eigenfrequencies of the rigid cavity are independent of ``rho``).
    return_fields : bool
        If True include nodal eigenvectors and mesh in the result.

    Returns
    -------
    dict
        ``frequencies_hz`` (list), ``mode_indices`` (list of (m,n,p)),
        ``mode_projection`` (correlation with the identified cosine mode),
        ``static_frequency_hz`` (the filtered zero mode), ``mass_total_kg``,
        ``rho``, ``n_dof``, ``n_elem``, ``mesh``, ``K``, ``M`` (optional).
    """
    n_elem = tuple(int(v) for v in n_elem)
    mesh = box_mesh(dims=n_elem, lengths=(Lx, Ly, Lz), element="hex8")
    K, M = assemble_acoustic_hex8(mesh)

    # Shift-invert around a slightly negative shift -> K + |sigma| M is SPD.
    sigma = -1.0
    k_req = min(n_modes + 1, mesh.n_nodes - 1)
    vals, vecs = eigsh(K, k=k_req, M=M, sigma=sigma, which="LM", tol=1e-12)
    order = np.argsort(vals)
    vals = vals[order]
    vecs = vecs[:, order]

    # Filter the zero-frequency static mode (lambda ~ 0, constant pressure).
    tol_static = 1e-8 * max(1.0, float(vals[-1]))
    static_vals = [float(v) for v in vals if float(v) < tol_static]
    dynamic_idx = [i for i, v in enumerate(vals) if float(v) >= tol_static]
    static_frequency = 0.0
    if static_vals:
        static_frequency = float(
            c / (2.0 * np.pi) * np.sqrt(max(0.0, static_vals[0]))
        )

    dynamic_idx = dynamic_idx[:n_modes]
    frequencies = [
        float(c / (2.0 * np.pi) * np.sqrt(max(0.0, float(vals[i]))))
        for i in dynamic_idx
    ]

    mode_indices = []
    mode_projection = []
    mode_shapes = []
    for i in dynamic_idx:
        phi = np.asarray(vecs[:, i]).ravel()
        m, n, p, corr = identify_mode_indices(mesh, phi, Lx, Ly, Lz)
        mode_indices.append([int(m), int(n), int(p)])
        mode_projection.append(float(corr))
        mode_shapes.append(phi)

    # Consistent mass total = rho * int 1 dV (verify volume consistency).
    ones = np.ones(mesh.n_nodes)
    volume = float(ones @ (M @ ones))
    mass_total = rho * volume

    result = {
        "Lx": float(Lx),
        "Ly": float(Ly),
        "Lz": float(Lz),
        "c": float(c),
        "rho": float(rho),
        "n_elem": list(n_elem),
        "n_nodes": int(mesh.n_nodes),
        "n_dof": int(mesh.n_nodes),
        "volume_m3": volume,
        "mass_total_kg": mass_total,
        "static_frequency_hz": static_frequency,
        "n_static_modes": len(static_vals),
        "frequencies_hz": frequencies,
        "mode_indices": mode_indices,
        "mode_projection": mode_projection,
        "eigenvalues_lambda": [
            float(vals[i]) for i in dynamic_idx
        ],
    }
    if return_fields:
        result["mesh_nodes"] = mesh.nodes
        result["mesh_connectivity"] = mesh.connectivity
        result["mode_shapes"] = mode_shapes
        result["K"] = K
        result["M"] = M
    return result
