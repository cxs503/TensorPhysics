"""Source-panel BEM for a heaving sphere in an unbounded inviscid fluid.

See the package docstring (:mod:`tensorphysics.bem_unbounded`) for the full
formulation.  This module provides:

* :func:`sphere_mesh`            -- constant-strength source-panel mesh of a
                                    full sphere (quadrilateral panels).
* :func:`sphere_radiation_solve` -- solve the heave radiation problem and
                                    return the source strengths, the surface
                                    potential and the added mass.
* :func:`sphere_added_mass`      -- convenience wrapper returning only the
                                    added mass.
* :func:`lamb_added_mass`        -- the Lamb (1932) closed form
                                    ``A = (2/3) pi rho R**3``.

The solver is deliberately self-contained (numpy + scipy only) so the
benchmark can be reproduced with a single command.
"""

from __future__ import annotations

import numpy as np
from scipy.special import roots_legendre

__all__ = [
    "sphere_mesh",
    "sphere_radiation_solve",
    "sphere_added_mass",
    "lamb_added_mass",
]


def lamb_added_mass(R: float, rho: float) -> float:
    """Lamb (1932) closed-form added mass of a heaving sphere.

    A = (2/3) * pi * rho * R**3

    Parameters
    ----------
    R : float
        Sphere radius (m).
    rho : float
        Fluid density (kg/m^3).

    Returns
    -------
    float
        Added mass (kg).
    """
    return (2.0 / 3.0) * np.pi * rho * R ** 3


def sphere_mesh(R: float, n_theta: int, n_phi: int) -> dict:
    """Build a constant-strength source-panel mesh of a full sphere.

    The sphere of radius ``R`` centred at the origin is divided into
    ``n_phi`` latitude bands and ``n_theta`` longitude sectors, giving
    ``n_phi * n_theta`` quadrilateral panels.  Panel centroids, outward
    normals, areas and corner coordinates are returned.

    Parameters
    ----------
    R : float
        Sphere radius (m).
    n_theta : int
        Number of longitude sectors.
    n_phi : int
        Number of latitude bands.

    Returns
    -------
    dict
        Arrays ``x, y, z`` (centroids), ``nx, ny, nz`` (outward normals),
        ``A`` (panel areas) and ``corners`` (4 corner points per panel, in
        the order (phi1,th1), (phi1,th2), (phi2,th1), (phi2,th2)).
    """
    phi_e = np.linspace(0.0, np.pi, n_phi + 1)
    th_e = np.linspace(0.0, 2.0 * np.pi, n_theta + 1)

    xs, ys, zs = [], [], []
    nxs, nys, nzs = [], [], []
    areas, corners = [], []

    for i in range(n_phi):
        p1, p2 = phi_e[i], phi_e[i + 1]
        pc = 0.5 * (p1 + p2)
        for j in range(n_theta):
            t1, t2 = th_e[j], th_e[j + 1]
            tc = 0.5 * (t1 + t2)
            xs.append(R * np.sin(pc) * np.cos(tc))
            ys.append(R * np.sin(pc) * np.sin(tc))
            zs.append(R * np.cos(pc))
            nxs.append(np.sin(pc) * np.cos(tc))
            nys.append(np.sin(pc) * np.sin(tc))
            nzs.append(np.cos(pc))
            areas.append(R ** 2 * (p2 - p1) * (t2 - t1) * np.sin(pc))
            cs = []
            for pp in (p1, p2):
                for tt in (t1, t2):
                    cs.append([
                        R * np.sin(pp) * np.cos(tt),
                        R * np.sin(pp) * np.sin(tt),
                        R * np.cos(pp),
                    ])
            corners.append(np.array(cs))

    return {
        "x": np.array(xs),
        "y": np.array(ys),
        "z": np.array(zs),
        "nx": np.array(nxs),
        "ny": np.array(nys),
        "nz": np.array(nzs),
        "A": np.array(areas),
        "corners": np.array(corners),
        "n_panels": len(areas),
    }


def _panel_quadrature(corners: np.ndarray, nq: int):
    """Gauss-Legendre quadrature points/weights on a flat quad panel.

    The panel is mapped from the reference square ``[-1, 1]^2`` with a
    bilinear map.  Returns ``(points (nq*nq, 3), weights (nq*nq,))`` where
    the weights already include the Jacobian (area element).
    """
    c00, c10, c01, c11 = corners[0], corners[1], corners[2], corners[3]
    nodes, weights = roots_legendre(nq)
    pts, wts = [], []
    for a, wa in zip(nodes, weights):
        for b, wb in zip(nodes, weights):
            u, v = a, b
            P = 0.25 * (
                (1 - u) * (1 - v) * c00
                + (1 + u) * (1 - v) * c10
                + (1 - u) * (1 + v) * c01
                + (1 + u) * (1 + v) * c11
            )
            dPdu = 0.25 * ((1 - v) * (-c00 + c10) + (1 + v) * (-c01 + c11))
            dPdv = 0.25 * ((1 - u) * (-c00 + c01) + (1 + u) * (-c10 + c11))
            dS = np.linalg.norm(np.cross(dPdu, dPdv))
            pts.append(P)
            wts.append(wa * wb * dS)
    return np.array(pts), np.array(wts)


def sphere_radiation_solve(mesh: dict, rho: float = 1000.0,
                           nq: int = 3) -> dict:
    """Solve the heave radiation problem for a sphere in unbounded fluid.

    Solves the BEM system ``H sigma = n_z`` (unit heave velocity), computes
    the surface potential and the added mass.

    Parameters
    ----------
    mesh : dict
        Sphere mesh from :func:`sphere_mesh`.
    rho : float
        Fluid density (kg/m^3).
    nq : int
        Order of the Gauss-Legendre quadrature used for the off-diagonal
        influence coefficients (default 3, i.e. 3x3 = 9 points per panel).

    Returns
    -------
    dict
        ``sigma`` (source strengths), ``phi`` (surface potential),
        ``A_added`` (added mass, kg), ``n_panels``, ``nq``.
    """
    x, y, z = mesh["x"], mesh["y"], mesh["z"]
    nx, ny, nz, A = mesh["nx"], mesh["ny"], mesh["nz"], mesh["A"]
    N = len(x)

    # Precompute quadrature points/weights for every panel.
    all_pts = np.zeros((N, nq * nq, 3))
    all_wts = np.zeros((N, nq * nq))
    for i in range(N):
        p, w = _panel_quadrature(mesh["corners"][i], nq)
        all_pts[i] = p
        all_wts[i] = w

    H = np.zeros((N, N))
    Gm = np.zeros((N, N))
    X = x[:, None]
    Y = y[:, None]
    Z = z[:, None]
    NX = nx[:, None]
    NY = ny[:, None]
    NZ = nz[:, None]

    for j in range(N):
        pj = all_pts[j]
        wj = all_wts[j]
        dx = X - pj[None, :, 0]
        dy = Y - pj[None, :, 1]
        dz = Z - pj[None, :, 2]
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        mask = np.ones(N, dtype=bool)
        mask[j] = False
        r_off = r[mask]
        dx_off = dx[mask]
        dy_off = dy[mask]
        dz_off = dz[mask]
        dot = dx_off * NX[mask] + dy_off * NY[mask] + dz_off * NZ[mask]
        # dG/dn_i = (1/4pi) ((x_i - xi).n_i) / r^3 ; G = -1/(4pi r)
        H[mask, j] = np.sum((dot / (4.0 * np.pi * r_off ** 3)) * wj[None, :], axis=1)
        Gm[mask, j] = np.sum((-1.0 / (4.0 * np.pi * r_off)) * wj[None, :], axis=1)
        # Diagonal: solid-angle term for H, circular-panel self-term for G.
        H[j, j] = 0.5
        Gm[j, j] = -np.sqrt(A[j] / np.pi) / 2.0

    sigma = np.linalg.solve(H, nz)
    phi = Gm @ sigma
    A_added = -rho * np.sum(phi * nz * A)

    return {
        "sigma": sigma,
        "phi": phi,
        "A_added": A_added,
        "n_panels": N,
        "nq": nq,
    }


def sphere_added_mass(R: float, rho: float = 1000.0,
                      n_theta: int = 50, n_phi: int = 40,
                      nq: int = 3) -> float:
    """Added mass of a heaving sphere in unbounded fluid (BEM).

    Convenience wrapper: builds the mesh, solves the radiation problem and
    returns the added mass in kg.

    Parameters
    ----------
    R : float
        Sphere radius (m).
    rho : float
        Fluid density (kg/m^3).
    n_theta, n_phi : int
        Mesh resolution (``n_theta * n_phi`` panels).
    nq : int
        Gauss quadrature order for the off-diagonal coefficients.

    Returns
    -------
    float
        Added mass (kg).
    """
    mesh = sphere_mesh(R, n_theta, n_phi)
    return sphere_radiation_solve(mesh, rho, nq)["A_added"]
