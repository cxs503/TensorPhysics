#!/usr/bin/env python3
"""Diagnose the momentum residual in the steady state for Ra=1e4."""
import sys
from pathlib import Path
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver import BoussinesqCavityFixed


def main():
    nx = 32
    Ra, Pr = 1e4, 0.71
    s = BoussinesqCavityFixed(nx, nx, Ra, Pr)
    h = s.h
    dt = 0.5 * h ** 2 / (4.0 * max(Pr, 1.0))
    t = 0.0
    while t < 2.0:
        s.step(dt)
        t += dt

    u, v, p, T = s.u, s.v, s.p, s.T
    print(f"steady state: t={t:.3f}")
    print(f"  Nu={s.nusselt():.4f}  u_max={s.max_velocity():.3f}")
    print(f"  p: min={p.min():.2f} max={p.max():.2f} mean={p.mean():.2f}")
    print(f"  Ra*Pr = {Ra*Pr:.1f}  (expected hydrostatic p scale)")

    # y-momentum residual at v-nodes (interior):
    # 0 = -dp/dy + Pr*(d2v/dx2 + d2v/dy2) + Ra*Pr*T + (u.d)v
    # approximate with central differences on the MAC grid
    # v at (i+1/2, j), p at (i+1/2, j+1/2)
    # dp/dy at v-node (i,j): (p[i,j] - p[i,j-1])/h  (j=1..ny-1)
    dpdy = (p[:, 1:] - p[:, :-1]) / h          # (nx, ny-1) -> at v-nodes j=1..ny-1
    # d2v/dy2 at v-node (i,j): (v[i,j+1]-2v[i,j]+v[i,j-1])/h^2
    d2vdy2 = (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]) / h ** 2   # (nx, ny-1)
    # d2v/dx2 at v-node (i,j): need v at i-1/2 and i+3/2 -> use v[i-1,j],v[i,j],v[i+1,j]
    # v is (nx, ny+1); v-node x-index i=0..nx-1. d2x uses v[i-1],v[i],v[i+1]
    vpad = np.empty((nx + 2, ny := s.ny + 1))
    vpad[1:-1, :] = v
    vpad[0, :] = v[0, :]
    vpad[-1, :] = v[-1, :]
    d2vdx2 = (vpad[2:, 1:-1] - 2 * v[1:-1, 1:-1] + vpad[:-2, 1:-1]) / h ** 2
    # T at v-nodes
    T_v = np.empty((nx, s.ny + 1))
    T_v[:, 1:-1] = 0.5 * (T[:, :-1] + T[:, 1:])
    T_v[:, 0] = T[:, 0]
    T_v[:, -1] = T[:, -1]
    # advection (u.d)v at v-nodes (approximate, central)
    uvn = 0.5 * (u[1:-1, :-1] + u[1:-1, 1:])  # rough
    # just report the pressure-buoyancy-diffusion part (dominant)
    resid = (-dpdy + Pr * (d2vdx2 + d2vdy2) + Ra * Pr * T_v[1:-1, 1:-1])
    print(f"  y-mom residual (no adv): max|.|={np.abs(resid).max():.3e}")
    print(f"  |dp/dy| max={np.abs(dpdy).max():.3e}  |Ra*Pr*T| max={np.abs(Ra*Pr*T_v).max():.3e}")
    print(f"  |Pr*d2v| max={np.abs(Pr*(d2vdx2+d2vdy2)).max():.3e}")


if __name__ == "__main__":
    main()
