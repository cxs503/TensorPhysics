"""Independent discrete-ring (corotational polygon) buckling eigenvalue.

Benchmark-side *verification instrument* for TP-CYLSHELL-EXT-PRESS.  It does
NOT import the TensorPhysics closed-form ``CylindricalShellExternalPressure``;
it builds a genuine discretised elastic ring (N straight segments with
extensional stiffness ``EA = E' t`` and bending stiffness ``EI = D_eff``,
plane strain ``E' = E / (1 - nu^2)``) loaded by a follower uniform external
pressure whose potential is ``+p * A`` (A = enclosed area of the polygon, the
exact potential of a pressure load).

Discrete model (per unit axial length):

    U_el = 1/2 (EA/h0) sum_j (L_j - h0)^2
         + 1/2 (EI/h0) sum_j (dphi_j - 2 pi / N)^2
    A    = 1/2 sum_j (x_j y_{j+1} - y_j x_{j+1})
    Pi   = U_el + p A

with ``h0 = 2 pi R / N`` the stress-free segment length, ``L_j`` the current
segment length and ``dphi_j`` the turning angle between consecutive segments.
Curvature is ``(dphi - 2 pi/N)/h0`` so that ``1/2 (EI/h0) sum dphi^2`` is the
discrete ``1/2 int EI kappa^2 ds``.

Because the pressure potential is quadratic in the node coordinates, the
stability problem is a *linear* generalised eigenproblem in the amplitudes of
a discrete Fourier mode ``n`` (radial/tangential, cos/sin):

    K_n(p) phi = p * (-G_n) phi

where ``K_n`` is the elastic Hessian at the uniformly pre-compressed
equilibrium polygon and ``G_n`` the second derivative of the enclosed area.
The smallest positive eigenvalue is the critical pressure ``p_n`` of mode n.

The pre-stress makes ``K_n`` weakly p-dependent; we iterate
``K_n(p) -> p_hat`` to self-consistency (converges in a few iterations).

NOTE (physics, proven by this model): the classical ring result
``p_cr = (n^2 - 1) EI / R^3`` (minimum at n = 2 -> ``3 EI / R^3``) is
recovered only when the O(a^2) mean radial contraction required by
inextensionality is retained.  A pure one-term energy estimate
``Pi = U_bend + p dA`` gives ``n^2 (n^2-1) EI / R^3`` (4x too high at n=2)
because it drops that contraction; the discrete model keeps it
automatically through the nonlinear segment-length kinematics.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eig as _geig

__all__ = ["mode_critical_pressure", "mode_curve", "solve_all_modes"]


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def _angles(N: int) -> np.ndarray:
    return 2.0 * np.pi * np.arange(N) / N


def _polygon_from_side(L: float, N: int, theta: np.ndarray):
    """Regular N-gon with side length ``L`` centred at the origin."""
    r = L / (2.0 * np.sin(np.pi / N))
    return r * np.cos(theta), r * np.sin(theta)


def _elastic_energy(x, y, N, h0, EA, EI):
    xn = np.roll(x, -1)
    yn = np.roll(y, -1)
    dx = xn - x
    dy = yn - y
    L = np.hypot(dx, dy)
    U_mem = 0.5 * (EA / h0) * np.sum((L - h0) ** 2)

    phi = np.arctan2(dy, dx)
    dphi = np.roll(phi, -1) - phi
    dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
    U_b = 0.5 * (EI / h0) * np.sum((dphi - 2.0 * np.pi / N) ** 2)
    return U_mem + U_b


def _area(x, y):
    xn = np.roll(x, -1)
    yn = np.roll(y, -1)
    return 0.5 * np.sum(x * yn - y * xn)


def _mode_basis(N: int, n: int, theta: np.ndarray) -> np.ndarray:
    """2N x 4 basis [a_c, a_s, b_c, b_s] for Fourier mode ``n``.

    u = (a_c cos n th + a_s sin n th) e_r + (b_c cos n th + b_s sin n th) e_theta
    (radial / tangential displacement amplitudes in metres).
    """
    c = np.cos(n * theta)
    s = np.sin(n * theta)
    ct = np.cos(theta)
    st = np.sin(theta)
    P = np.zeros((2 * N, 4))
    # x component: u_r * cos th - u_t * sin th
    P[:N, 0] = c * ct
    P[:N, 1] = s * ct
    P[:N, 2] = -c * st
    P[:N, 3] = -s * st
    # y component: u_r * sin th + u_t * cos th
    P[N:, 0] = c * st
    P[N:, 1] = s * st
    P[N:, 2] = c * ct
    P[N:, 3] = s * ct
    return P


def _equilibrium_side(p: float, N: int, h0: float, EA: float) -> float:
    """Side length of the uniformly compressed (pre-stressed) regular N-gon.

    Minimises U_mem(L) + p A(L):  (EA/h0)(L - h0) + (p/2) L cot(pi/N) = 0.
    """
    if p == 0.0:
        return h0
    cot = 1.0 / np.tan(np.pi / N)
    return EA / (EA / h0 + 0.5 * p * cot)


def _hessians(N, n, x0, y0, P, h0, EA, EI, eps):
    """Elastic Hessian K (4x4) and area Hessian G (4x4) in mode amplitudes."""
    xb = np.concatenate([x0, y0])

    def U(q):
        xx = xb + P @ q
        return _elastic_energy(xx[:N], xx[N:], N, h0, EA, EI)

    def A(q):
        xx = xb + P @ q
        return _area(xx[:N], xx[N:])

    K = np.zeros((4, 4))
    G = np.zeros((4, 4))
    U0 = U(np.zeros(4))
    A0 = A(np.zeros(4))
    for i in range(4):
        ei = np.zeros(4)
        ei[i] = eps
        K[i, i] = (U(ei) - 2.0 * U0 + U(-ei)) / eps ** 2
        G[i, i] = (A(ei) - 2.0 * A0 + A(-ei)) / eps ** 2
        for j in range(i + 1, 4):
            ej = np.zeros(4)
            ej[j] = eps
            kij = (U(ei + ej) - U(ei - ej) - U(-ei + ej) + U(-ei - ej)) / (4.0 * eps ** 2)
            gij = (A(ei + ej) - A(ei - ej) - A(-ei + ej) + A(-ei - ej)) / (4.0 * eps ** 2)
            K[i, j] = K[j, i] = kij
            G[i, j] = G[j, i] = gij
    return K, G


def _mode_pcrit_at_p(p: float, n: int, N: int, theta, P, h0, EA, EI,
                     eps: float) -> float:
    """Smallest positive generalized eigenvalue of mode ``n`` at pressure p.

    Returns ``-inf`` when the mode has already lost stability at p.
    """
    L = _equilibrium_side(p, N, h0, EA)
    x0, y0 = _polygon_from_side(L, N, theta)
    K, G = _hessians(N, n, x0, y0, P, h0, EA, EI, eps)
    w = _geig(K, -G, right=False)
    w = w[np.abs(np.imag(w)) < 1e-6 * np.maximum(1.0, np.abs(w))]
    w = np.real(w)
    w = w[w > 0.0]
    return float(np.min(w)) if w.size else -np.inf


def mode_critical_pressure(n: int, E: float, nu: float, t: float, R: float,
                           N: int = 96, n_bisect: int = 48) -> float:
    """Critical external pressure of mode ``n`` from the discrete ring model.

    The elastic Hessian ``K_n(p)`` depends weakly on p through the uniform
    pre-compression, so the stability limit solves the fixed point
    ``p = p_crit(p)`` (``p_crit`` decreases with p).  Bracketed bisection:
    ``f(0) > 0`` (linear Hessian still stable) and ``f(hi) < 0``.
    """
    theta = _angles(N)
    h0 = 2.0 * np.pi * R / N
    Ep = E / (1.0 - nu ** 2)            # plane strain
    EA = Ep * t
    EI = Ep * t ** 3 / 12.0
    P = _mode_basis(N, n, theta)
    eps = 1.0e-4 * R

    def f(p):
        return _mode_pcrit_at_p(p, n, N, theta, P, h0, EA, EI, eps) - p

    lo = 0.0
    hi = float(_mode_pcrit_at_p(0.0, n, N, theta, P, h0, EA, EI, eps))
    if not np.isfinite(hi) or hi <= 0.0:
        raise RuntimeError(f"mode n={n}: no positive linear eigenvalue")
    # expand hi until f(hi) < 0 (pre-stress softening)
    for _ in range(40):
        if f(hi) < 0.0:
            break
        hi *= 2.0
    else:
        raise RuntimeError(f"mode n={n}: could not bracket the fixed point")

    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mode_curve(E: float, nu: float, t: float, R: float, n_modes,
               N: int = 96) -> dict:
    """Discrete-ring critical pressure for each Fourier mode n."""
    return {int(n): mode_critical_pressure(int(n), E, nu, t, R, N=N)
            for n in n_modes}


def solve_all_modes(E: float, nu: float, t: float, R: float, n_modes,
                    N: int = 96) -> dict:
    """Convenience wrapper: mode curve + minimum (critical mode)."""
    curve = mode_curve(E, nu, t, R, n_modes, N=N)
    n_crit = min(curve, key=lambda k: curve[k])
    return {"p_curve": {str(k): v for k, v in curve.items()},
            "n_crit": int(n_crit), "p_cr": float(curve[n_crit]), "N": int(N)}
