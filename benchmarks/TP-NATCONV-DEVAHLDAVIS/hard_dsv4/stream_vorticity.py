#!/usr/bin/env python3
"""Independent streamfunction-vorticity solver for the de Vahl Davis (1983)
natural-convection benchmark -- a second, structurally different discretisation
used to audit the reference values (Nu = 2.243 / 4.519 / 8.800 at Pr = 0.71).

Formulation (velocity scale kappa/L)::

    dw/dt + u dw/dx + v dw/dy = Pr lap(w) + Ra*Pr dT/dx
    dT/dt + u dT/dx + v dT/dy = lap(T)
    lap(psi) = -w,   u = dpsi/dy,  v = -dpsi/dx

Hot left (T=1) / cold right (T=0) / adiabatic top-bottom, no-slip walls
(psi=0 on the boundary).  Explicit central differences; the Poisson step is a
sparse LU (Dirichlet psi=0), independent of the MAC+projection ``StaggeredFVM``.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DEVAHLDAVIS_REF = {1e4: 2.243, 1e5: 4.519, 1e6: 8.800}


class StreamVorticity:
    """Streamfunction-vorticity solver on a uniform cell-centred grid."""

    def __init__(self, n: int, Ra: float, Pr: float = 0.71) -> None:
        self.n = int(n)
        self.h = 1.0 / n
        self.Ra = float(Ra)
        self.Pr = float(Pr)
        self.T = np.full((n, n), 0.5)
        self.w = np.zeros((n, n))
        self.psi = np.zeros((n, n))
        self.u = np.zeros((n, n))
        self.v = np.zeros((n, n))
        self._lu = self._build_poisson()

    def _build_poisson(self):
        """Dirichlet 5-point Laplacian (psi=0 on the boundary), sparse LU."""
        n = self.n
        N = n * n
        rows, cols, vals = [], [], []
        for j in range(n):
            for i in range(n):
                k = i + j * n
                diag = 0.0
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < n and 0 <= jj < n:
                        rows.append(k); cols.append(ii + jj * n)
                        vals.append(1.0)
                        diag -= 1.0
                rows.append(k); cols.append(k); vals.append(diag)
        A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
        return spla.splu(A)

    # -- spatial operators ------------------------------------------------------
    def _T_ghost(self) -> tuple[np.ndarray, np.ndarray]:
        gx = np.empty((self.n + 2, self.n))
        gx[1:-1, :] = self.T
        gx[0, :] = 2.0 - self.T[0, :]          # hot wall x=0: T=1
        gx[-1, :] = -self.T[-1, :]             # cold wall x=1: T=0
        gy = np.empty((self.n, self.n + 2))
        gy[:, 1:-1] = self.T
        gy[:, 0] = self.T[:, 0]                # adiabatic
        gy[:, -1] = self.T[:, -1]
        return gx, gy

    def _dTdx(self) -> np.ndarray:
        gx, _ = self._T_ghost()
        return (gx[2:, :] - gx[:-2, :]) / (2.0 * self.h)

    def _advect_T(self) -> np.ndarray:
        gx, gy = self._T_ghost()
        dTdx = (gx[2:, :] - gx[:-2, :]) / (2.0 * self.h)
        dTdy = (gy[:, 2:] - gy[:, :-2]) / (2.0 * self.h)
        return self.u * dTdx + self.v * dTdy

    def _lap_T(self) -> np.ndarray:
        gx, gy = self._T_ghost()
        d2x = (gx[2:, :] - 2.0 * gx[1:-1, :] + gx[:-2, :]) / self.h ** 2
        d2y = (gy[:, 2:] - 2.0 * gy[:, 1:-1] + gy[:, :-2]) / self.h ** 2
        return d2x + d2y

    def _advect_w(self) -> np.ndarray:
        gw = np.zeros((self.n + 2, self.n + 2))
        gw[1:-1, 1:-1] = self.w
        dwdx = (gw[2:, 1:-1] - gw[:-2, 1:-1]) / (2.0 * self.h)
        dwdy = (gw[1:-1, 2:] - gw[1:-1, :-2]) / (2.0 * self.h)
        return self.u * dwdx + self.v * dwdy

    def _lap_w(self) -> np.ndarray:
        gw = np.zeros((self.n + 2, self.n + 2))
        gw[1:-1, 1:-1] = self.w
        d2x = (gw[2:, 1:-1] - 2.0 * gw[1:-1, 1:-1] + gw[:-2, 1:-1]) / self.h ** 2
        d2y = (gw[1:-1, 2:] - 2.0 * gw[1:-1, 1:-1] + gw[1:-1, :-2]) / self.h ** 2
        return d2x + d2y

    # -- Poisson solve --------------------------------------------------------------
    def _solve_psi(self) -> None:
        """Solve lap(psi) = -w with psi=0 on the boundary (sparse LU)."""
        rhs = (-self.w * self.h ** 2).ravel()
        self.psi = self._lu.solve(rhs).reshape(self.n, self.n)

    def _velocity_from_psi(self) -> None:
        """u = dpsi/dy, v = -dpsi/dx (central, ghost psi=0)."""
        g = np.zeros((self.n + 2, self.n + 2))
        g[1:-1, 1:-1] = self.psi
        self.u = (g[1:-1, 2:] - g[1:-1, :-2]) / (2.0 * self.h)
        self.v = -(g[2:, 1:-1] - g[:-2, 1:-1]) / (2.0 * self.h)

    def _wall_vorticity(self) -> None:
        """Vorticity on the walls from the no-slip condition (psi=0)."""
        n, h = self.n, self.h
        g = np.zeros((self.n + 2, self.n + 2))
        g[1:-1, 1:-1] = self.psi
        self.w[0, :] = -2.0 * g[1, 1:-1] / h ** 2
        self.w[-1, :] = -2.0 * g[-2, 1:-1] / h ** 2
        self.w[:, 0] = -2.0 * g[1:-1, 1] / h ** 2
        self.w[:, -1] = -2.0 * g[1:-1, -2] / h ** 2

    # -- time step ----------------------------------------------------------------
    def step(self, dt: float) -> None:
        self._solve_psi()
        self._velocity_from_psi()
        self._wall_vorticity()
        self.T = self.T + dt * (-self._advect_T() + self._lap_T())
        self.w = self.w + dt * (-self._advect_w() + self.Pr * self._lap_w()
                                + self.Ra * self.Pr * self._dTdx())

    def nusselt(self) -> float:
        """Mean Nu on the hot wall: -mean(dT/dx at x=0)."""
        gx, _ = self._T_ghost()
        dTdx0 = (-3.0 * 1.0 + 4.0 * self.T[0, :] - self.T[1, :]) / (2.0 * self.h)
        return float(-np.mean(dTdx0))

    def max_velocity(self) -> float:
        return float(np.hypot(self.u, self.v).max())


def _auto_dt(h: float, Pr: float, safety: float = 0.4) -> float:
    return safety * h ** 2 / (4.0 * max(Pr, 1.0))


def run_case(n: int, Ra: float, Pr: float, *, t_final: float,
             dt: float | None = None) -> dict:
    s = StreamVorticity(n, Ra, Pr)
    if dt is None:
        dt = _auto_dt(s.h, Pr)
    t = 0.0
    step = 0
    while t < t_final:
        s.step(dt)
        t += dt
        step += 1
    return {"n": n, "Ra": Ra, "Pr": Pr, "dt": dt, "t": t, "steps": step,
            "nu": s.nusselt(), "max_velocity": s.max_velocity()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ra", type=float, default=1e4)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--t-final", type=float, default=1.0)
    args = ap.parse_args()
    ref = DEVAHLDAVIS_REF.get(args.Ra, 2.243)
    rec = run_case(args.n, args.Ra, 0.71, t_final=args.t_final)
    rel = abs(rec["nu"] - ref) / ref
    print(f"StreamVorticity Ra={args.Ra:g} n={args.n}: "
          f"Nu={rec['nu']:.4f} (ref {ref}) rel={rel*100:.2f}% "
          f"steps={rec['steps']} t={rec['t']:.3f} max|u|={rec['max_velocity']:.2f}")
