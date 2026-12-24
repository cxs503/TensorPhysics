#!/usr/bin/env python3
"""INDEPENDENT verification of the clamped square plate reference (audit m33714).

Solves D * nabla^4 w = q on [0,a]x[0,b] with FULLY CLAMPED edges
(w = 0 and dw/dn = 0) using the standard 9-point biharmonic
finite-difference stencil

    nabla^4 w ~= [20 w0 - 8 (E+W+N+S) + 2 (NE+NW+SE+SW) + (2E+2W+2N+2S)] / h^4

with even (mirror) ghost nodes for the clamped condition dw/dn = 0.
This method is fully independent of the Ritz / clamped-beam-eigenfunction
solver under review (tensorphysics.grounding_damage.panel.VonKarmanPanel).

alpha_num = w_center * D / (q a^4)  should equal 0.00126
(Timoshenko & Woinowsky-Krieger 1959, Table 35).

Stencil consistency check: the 9-point stencil annihilates all polynomials
of degree <= 3 (row sum 0, correct for linear/cubic fields), which is the
standard O(h^2)-accurate biharmonic discretisation.
"""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

E, nu, t, q, a, b = 206e9, 0.3, 0.02, 1e4, 1.0, 1.0
D = E * t**3 / (12.0 * (1.0 - nu**2))

STENCIL = ((1, 0, -8), (-1, 0, -8), (0, 1, -8), (0, -1, -8),
           (1, 1, 2), (1, -1, 2), (-1, 1, 2), (-1, -1, 2),
           (2, 0, 1), (-2, 0, 1), (0, 2, 1), (0, -2, 1))


def solve_clamped(N):
    h = a / (N + 1)
    idx = {(i, j): (i - 1) * N + (j - 1) for i in range(1, N + 1) for j in range(1, N + 1)}
    n = N * N
    A = lil_matrix((n, n))
    rhs = np.zeros(n)

    def val(i, j):
        """row index for a possibly boundary/ghost point, or None if w=0."""
        if i == 0 or i == N + 1 or j == 0 or j == N + 1:
            return None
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
            rhs[r] = q * h**4 / D
            A[r, r] += 20.0
            for (di, dj, c) in STENCIL:
                k = val(i + di, j + dj)
                if k is not None:
                    A[r, k] += c
    w = spsolve(A.tocsr(), rhs)
    ci, cj = (N + 1) // 2, (N + 1) // 2
    return w[idx[(ci, cj)]], h


if __name__ == "__main__":
    prev = None
    for N in (41, 81, 161):
        wc, h = solve_clamped(N)
        alpha = wc * D / (q * a**4)
        line = (f"N={N:4d}  h={h:.5f}  w_center={wc:.8e} m  alpha={alpha:.7f}  "
                f"vs 0.00126: {abs(alpha - 0.00126) / 0.00126:.4%}")
        if prev is not None:
            line += f"  (prev-step delta {alpha - prev:+.2e})"
        print(line)
        prev = alpha
    print("note: clamped BC uses even/mirror ghost nodes; stencil is the standard")
    print("      O(h^2) 9-point biharmonic discretisation (row sum 0).")
