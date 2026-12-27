#!/usr/bin/env python3
"""Independent re-computation of the clamped square plate reference value.

The benchmark reference is ``w_max = alpha * q * a^4 / D`` with
``alpha = 0.00126`` (Timoshenko & Woinowsky-Krieger 1959, clamped square
plate under uniform load).  Before running the FEM we re-derive ``alpha``
with routes that share no code with the FEM solver under test:

route 1  closed-form arithmetic of the quoted formula (D and w_max);
route 2  13-point biharmonic finite differences with even (mirror) ghost
         nodes enforcing dw/dn = 0 (O(h^2), Richardson extrapolated);
route 3  Ritz-Galerkin on clamped-clamped beam eigenfunctions (analytic
         basis, exact clamped BCs, numerical quadrature only).

Usage (standalone)::

    python benchmarks/TP-PLATE-CLAMPED-SQUARE/audit_independent_ref.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

BENCH_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# route 1 -- closed form
# ----------------------------------------------------------------------------


def closed_form(a: float, q: float, E: float, nu: float, h: float,
                alpha: float) -> dict:
    D = E * h ** 3 / (12.0 * (1.0 - nu ** 2))
    w = alpha * q * a ** 4 / D
    return {"D_Nm": D, "w_max_m": w, "alpha": alpha}


# ----------------------------------------------------------------------------
# route 2 -- finite differences (independent discretisation)
# ----------------------------------------------------------------------------

_STENCIL = ((1, 0, -8), (-1, 0, -8), (0, 1, -8), (0, -1, -8),
            (1, 1, 2), (1, -1, 2), (-1, 1, 2), (-1, -1, 2),
            (2, 0, 1), (-2, 0, 1), (0, 2, 1), (0, -2, 1))


def fd_center_deflection(a: float, q: float, D: float, N: int):
    """Clamped square plate by the 13-point biharmonic stencil.

    Interior grid ``N x N`` on ``(0, a)^2``; boundary values are ``w = 0``
    and points outside the domain are folded back by even reflection about
    the edge, which enforces ``dw/dn = 0`` to second order.
    """
    h = a / (N + 1)
    idx = {(i, j): (i - 1) * N + (j - 1)
           for i in range(1, N + 1) for j in range(1, N + 1)}
    A = lil_matrix((N * N, N * N))
    rhs = np.zeros(N * N)

    def col(i, j):
        if i == 0 or i == N + 1 or j == 0 or j == N + 1:
            return None                      # w = 0 on the boundary
        if i < 0:
            i = -i
        elif i > N + 1:
            i = 2 * (N + 1) - i
        if j < 0:
            j = -j
        elif j > N + 1:
            j = 2 * (N + 1) - j
        if i == 0 or i == N + 1 or j == 0 or j == N + 1:
            return None
        return idx[(i, j)]

    for i in range(1, N + 1):
        for j in range(1, N + 1):
            r = idx[(i, j)]
            rhs[r] = q * h ** 4 / D
            A[r, r] += 20.0
            for di, dj, c in _STENCIL:
                k = col(i + di, j + dj)
                if k is not None:
                    A[r, k] += c
    w = spsolve(A.tocsr(), rhs)
    ci = cj = (N + 1) // 2
    return float(w[idx[(ci, cj)]]), h


def fd_study(a: float, q: float, D: float, grids=(41, 81, 161)) -> dict:
    rows = []
    for N in grids:
        wc, h = fd_center_deflection(a, q, D, N)
        rows.append({"N": N, "h_m": h, "w_c_m": wc,
                     "alpha": wc * D / (q * a ** 4)})
    # O(h^2) Richardson extrapolation from the two finest grids
    fine, coarse = rows[-1], rows[-2]
    r2 = (coarse["h_m"] / fine["h_m"]) ** 2
    alpha_ext = (r2 * fine["alpha"] - coarse["alpha"]) / (r2 - 1.0)
    return {"grids": rows, "alpha_richardson": float(alpha_ext)}


# ----------------------------------------------------------------------------
# route 3 -- Ritz-Galerkin on clamped-clamped beam eigenfunctions
# ----------------------------------------------------------------------------


def clamped_beam_betas(n_modes: int) -> np.ndarray:
    """Roots of ``cos(b) cosh(b) = 1`` (clamped-clamped beam eigenvalues)."""
    out = []
    f = lambda x: np.cos(x) * np.cosh(x) - 1.0
    for m in range(1, n_modes + 1):
        est = (m + 0.5) * np.pi
        lo, hi = est - 0.6, est + 0.6
        if f(lo) * f(hi) > 0:                 # widen if the estimate missed
            lo, hi = est - 1.2, est + 1.2
        out.append(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14))
    return np.array(out)


def beam_mode(b: float, xi: np.ndarray, kind: str):
    """Clamped-clamped mode shape on ``xi in [0, 1]`` (stable half-range form).

    ``kind="sym"`` (odd mode numbers, root condition tan(b/2)+tanh(b/2)=0)::

        phi = cos(b (xi-1/2))/cos(b/2) - cosh(b (xi-1/2))/cosh(b/2)

    ``kind="anti"`` (even mode numbers, root condition tan(b/2)-tanh(b/2)=0)::

        phi = sin(b (xi-1/2))/sin(b/2) - sinh(b (xi-1/2))/sinh(b/2)

    Both satisfy phi = dphi/dxi = 0 at xi = 0 and xi = 1, and the fourth
    derivative equals b^4 times phi.  The textbook
    ``cosh(b xi) - cos(b xi) - s (sinh(b xi) - sin(b xi))`` form suffers
    catastrophic cancellation for b > 20 and is deliberately not used.
    """
    xi = np.asarray(xi, dtype=float)
    z = b * (xi - 0.5)
    if kind == "sym":
        cc, ch = np.cos(b / 2.0), np.cosh(b / 2.0)
        c = np.cos(z) / cc - np.cosh(z) / ch
        dc = -b * np.sin(z) / cc - b * np.sinh(z) / ch
        ddc = -b ** 2 * np.cos(z) / cc - b ** 2 * np.cosh(z) / ch
    else:
        cs, sh = np.sin(b / 2.0), np.sinh(b / 2.0)
        c = np.sin(z) / cs - np.sinh(z) / sh
        dc = b * np.cos(z) / cs - b * np.cosh(z) / sh
        ddc = -b ** 2 * np.sin(z) / cs - b ** 2 * np.sinh(z) / sh
    return c, dc, ddc


def mode_kind(b: float) -> str:
    """Classify an eigenvalue by the root condition it satisfies."""
    sym = abs(np.tan(b / 2.0) + np.tanh(b / 2.0))
    anti = abs(np.tan(b / 2.0) - np.tanh(b / 2.0))
    return "sym" if sym < anti else "anti"


def mode_bc_residual(b: float, kind: str) -> float:
    """Max |phi|, |dphi/dxi| at both ends (must vanish for a clamped mode)."""
    ends = np.array([0.0, 1.0])
    c, dc, _ = beam_mode(b, ends, kind)
    return float(max(np.max(np.abs(c)), np.max(np.abs(dc))))


def ritz_clamped_square(a: float, q: float, D: float, n_modes: int = 16,
                        n_quad: int = 400) -> dict:
    """Ritz solution ``w = sum A_mn phi_m(x/a) phi_n(y/a)`` of the clamped plate.

    Bilinear form (Kirchhoff; for clamped BCs the Poisson terms cancel
    identically because ``int phi'' phi = -int phi' phi'`` with ``phi = 0``
    at both ends)::

        a(w, v)/D = (1/a^2) [L_mp M_nq + M_mp L_nq + 2 S_mp S_nq]
        load      = q a^2 F_p F_q

    with ``M = int phi_m phi_p``, ``K = int phi_m'' phi_p``,
    ``L = int phi_m'' phi_p''``, ``S = int phi_m' phi_p'``, ``F = int phi_m``.
    """
    betas = clamped_beam_betas(n_modes)
    kinds = [mode_kind(b) for b in betas]
    bc_res = max(mode_bc_residual(b, k) for b, k in zip(betas, kinds))

    xi, wt = np.polynomial.legendre.leggauss(n_quad)
    xi = 0.5 * (1.0 + xi)
    wt = 0.5 * wt

    P = np.zeros((n_modes, n_quad))
    dP = np.zeros_like(P)
    ddP = np.zeros_like(P)
    for m, (b, k) in enumerate(zip(betas, kinds)):
        P[m], dP[m], ddP[m] = beam_mode(b, xi, k)

    M = np.einsum("mq,pq,q->mp", P, P, wt)
    S = np.einsum("mq,pq,q->mp", dP, dP, wt)
    K = np.einsum("mq,pq,q->mp", ddP, P, wt)
    L = np.einsum("mq,pq,q->mp", ddP, ddP, wt)
    F = np.einsum("mq,q->m", P, wt)

    # mass-normalise the modes so that M -> identity
    nrm = np.sqrt(np.diag(M))
    for X in (M, S, K, L):
        X /= np.outer(nrm, nrm)
    F = F / nrm
    orth_err = float(np.max(np.abs(M - np.eye(n_modes))))

    # a(w_mn, v_pq)/D = L_mp M_nq + M_mp L_nq + nu(K_mp K_qn + K_pm K_nq)
    #                    + 2(1-nu) S_mp S_nq,  and K = -S so the nu terms
    #                    collapse to 2 S_mp S_nq (clamped plate: w is nu-free).
    B = (np.einsum("mp,nq->mnpq", L, M)
         + np.einsum("mp,nq->mnpq", M, L)
         + 2.0 * np.einsum("mp,nq->mnpq", S, S))
    Bmat = B.reshape(n_modes ** 2, n_modes ** 2)
    rhs = (q * a ** 4 / D) * np.outer(F, F).ravel()
    A = np.linalg.solve(Bmat.T, rhs).reshape(n_modes, n_modes)

    c_half = np.array([beam_mode(b, np.array([0.5]), k)[0][0] / nrm[m]
                       for m, (b, k) in enumerate(zip(betas, kinds))])
    w_c = float(c_half @ A @ c_half)
    return {"n_modes": n_modes, "n_quad": n_quad, "betas": betas.tolist(),
            "kinds": kinds, "orthogonality_error": orth_err,
            "bc_residual": bc_res,
            "A": A, "nrm": nrm, "w_c_m": w_c,
            "alpha": w_c * D / (q * a ** 4)}


def ritz_field(ritz: dict, xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Evaluate the Ritz deflection on the tensor grid ``(xi, eta) in [0,1]^2``."""
    betas = np.asarray(ritz["betas"])
    kinds = ritz["kinds"]
    nrm = np.asarray(ritz["nrm"])
    A = np.asarray(ritz["A"])
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    Px = np.stack([beam_mode(b, xi, k)[0] / nrm[m]
                   for m, (b, k) in enumerate(zip(betas, kinds))])
    Py = np.stack([beam_mode(b, eta, k)[0] / nrm[m]
                   for m, (b, k) in enumerate(zip(betas, kinds))])
    return np.einsum("mx,mn,ny->xy", Px, A, Py)


# ----------------------------------------------------------------------------
# audit driver
# ----------------------------------------------------------------------------


def run_audit(a: float, q: float, E: float, nu: float, h: float,
              alpha_ref: float, n_modes: int = 16) -> dict:
    r1 = closed_form(a, q, E, nu, h, alpha_ref)
    D = r1["D_Nm"]
    r2 = fd_study(a, q, D)
    r3 = ritz_clamped_square(a, q, D, n_modes=n_modes)

    def rel(x):
        return float(abs(x - alpha_ref) / alpha_ref)

    return {
        "route1_closed_form": r1,
        "route2_finite_difference": r2,
        "route3_ritz_beam_eigenfunctions": {
            "n_modes": r3["n_modes"], "n_quad": r3["n_quad"],
            "orthogonality_error": r3["orthogonality_error"],
            "bc_residual": r3["bc_residual"],
            "w_c_m": r3["w_c_m"], "alpha": r3["alpha"],
            "betas": r3["betas"], "kinds": r3["kinds"],
        },
        "alpha_ref": alpha_ref,
        "rel_dev_vs_ref": {
            "finite_difference_richardson": rel(r2["alpha_richardson"]),
            "ritz": rel(r3["alpha"]),
        },
        "verdict_reference": (
            "CONSISTENT"
            if max(rel(r2["alpha_richardson"]), rel(r3["alpha"])) < 0.01
            else "INCONSISTENT"),
    }


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description="independent reference audit")
    p.add_argument("--a", type=float, default=1.0)
    p.add_argument("--q", type=float, default=1000.0)
    p.add_argument("--E", type=float, default=210e9)
    p.add_argument("--nu", type=float, default=0.3)
    p.add_argument("--h", type=float, default=0.01)
    p.add_argument("--alpha-ref", type=float, default=0.00126)
    p.add_argument("--n-modes", type=int, default=16)
    p.add_argument("--output", type=str, default=str(BENCH_DIR / "ref_audit.json"))
    args = p.parse_args()

    out = run_audit(args.a, args.q, args.E, args.nu, args.h, args.alpha_ref,
                    n_modes=args.n_modes)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print("route1 closed form :", out["route1_closed_form"])
    print("route2 FD grids    :", [(g["N"], g["alpha"])
                                   for g in out["route2_finite_difference"]["grids"]])
    print("route2 FD richardson alpha:", out["route2_finite_difference"]["alpha_richardson"])
    r3 = out["route3_ritz_beam_eigenfunctions"]
    print("route3 Ritz alpha  :", r3["alpha"], "orth", r3["orthogonality_error"],
          "bc", r3["bc_residual"])
    print("rel dev vs ref     :", out["rel_dev_vs_ref"])
    print("reference audit verdict:", out["verdict_reference"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
