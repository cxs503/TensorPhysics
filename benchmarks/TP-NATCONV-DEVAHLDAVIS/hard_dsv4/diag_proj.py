#!/usr/bin/env python3
"""Diagnostic round 2: test the standard (divergence-free) projection.

The base ``StaggeredFVM.project`` solves ``lap(phi) = (div(u*) - dt*div(f))/dt``
which leaves ``div(u) = dt*div(f)`` -- a spurious mass source for a Boussinesq
body force whose divergence is ``Ra*Pr*dT/dy``.  The standard projection is
``lap(phi) = div(u*)/dt`` (body force already inside ``u*``), giving
``div(u) = 0``.  This module overrides ``project`` with the standard form and
combines it with the corrected physics (``nu=Pr``, ``Ra*Pr*T``).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorphysics.interface_conservation.fvm import StaggeredFVM  # noqa: E402

DEVAHLDAVIS_REF = {1e4: 2.243, 1e5: 4.519, 1e6: 8.800}


class StdProjectCavity(StaggeredFVM):
    """Boussinesq cavity: corrected physics + standard divergence-free projection."""

    def __init__(self, nx: int, ny: int, Ra: float, Pr: float = 0.71,
                 kappa: float = 0.8, fix_proj: bool = True) -> None:
        super().__init__(nx, ny, lx=1.0, ly=1.0, re=1.0 / Pr, rho=1.0,
                         kappa=kappa)
        self.Ra = float(Ra)
        self.Pr = float(Pr)
        self.T_hot = 1.0
        self.T_cold = 0.0
        self.T = np.full((nx, ny), 0.5)
        self.set_closed_cavity(lid=0.0)
        self._fix_proj = fix_proj

    def _T_ghost_x(self) -> np.ndarray:
        g = np.empty((self.nx + 2, self.ny))
        g[1:-1, :] = self.T
        g[0, :] = 2.0 * self.T_hot - self.T[0, :]
        g[-1, :] = 2.0 * self.T_cold - self.T[-1, :]
        return g

    def _T_ghost_y(self) -> np.ndarray:
        g = np.empty((self.nx, self.ny + 2))
        g[:, 1:-1] = self.T
        g[:, 0] = self.T[:, 0]
        g[:, -1] = self.T[:, -1]
        return g

    def _T_advection(self) -> np.ndarray:
        h = self.h
        Tgx = self._T_ghost_x()
        Tgy = self._T_ghost_y()
        T_left_lo = Tgx[:-2, :]
        T_left_hi = Tgx[1:-1, :]
        T_left_avg = 0.5 * (T_left_lo + T_left_hi)
        u_left = self.u[:-1, :]
        T_left = (self.kappa * T_left_avg
                  + (1.0 - self.kappa) * np.where(u_left > 0, T_left_lo, T_left_hi))
        T_right_lo = Tgx[1:-1, :]
        T_right_hi = Tgx[2:, :]
        T_right_avg = 0.5 * (T_right_lo + T_right_hi)
        u_right = self.u[1:, :]
        T_right = (self.kappa * T_right_avg
                   + (1.0 - self.kappa) * np.where(u_right > 0, T_right_lo, T_right_hi))
        adv_x = (u_right * T_right - u_left * T_left) / h
        T_bot_lo = Tgy[:, :-2]
        T_bot_hi = Tgy[:, 1:-1]
        T_bot_avg = 0.5 * (T_bot_lo + T_bot_hi)
        v_bot = self.v[:, :-1]
        T_bot = (self.kappa * T_bot_avg
                 + (1.0 - self.kappa) * np.where(v_bot > 0, T_bot_lo, T_bot_hi))
        T_top_lo = Tgy[:, 1:-1]
        T_top_hi = Tgy[:, 2:]
        T_top_avg = 0.5 * (T_top_lo + T_top_hi)
        v_top = self.v[:, 1:]
        T_top = (self.kappa * T_top_avg
                 + (1.0 - self.kappa) * np.where(v_top > 0, T_top_lo, T_top_hi))
        adv_y = (v_top * T_top - v_bot * T_bot) / h
        return adv_x + adv_y

    def _T_diffusion(self) -> np.ndarray:
        h = self.h
        Tgx = self._T_ghost_x()
        Tgy = self._T_ghost_y()
        d2x = (Tgx[2:, :] - 2.0 * Tgx[1:-1, :] + Tgx[:-2, :]) / h ** 2
        d2y = (Tgy[:, 2:] - 2.0 * Tgy[:, 1:-1] + Tgy[:, :-2]) / h ** 2
        return d2x + d2y

    def _buoyancy(self) -> np.ndarray:
        """``Ra*Pr*T`` at the ``v``-nodes (interpolated), (nx, ny+1)."""
        T_v = np.empty((self.nx, self.ny + 1))
        T_v[:, 1:-1] = 0.5 * (self.T[:, :-1] + self.T[:, 1:])
        T_v[:, 0] = self.T[:, 0]
        T_v[:, -1] = self.T[:, -1]
        return self.Ra * self.Pr * T_v

    def step_temperature(self, dt: float) -> None:
        self.T = self.T + dt * (-self._T_advection() + self._T_diffusion())

    def step(self, dt: float) -> None:
        self.body_force_y = self._buoyancy()
        super().step(dt)
        self.step_temperature(dt)

    def project(self, dt: float, body_force_y=None) -> None:
        """Standard projection: ``lap(phi) = div(u*)/dt`` -> ``div(u)=0``."""
        div = self.divergence()
        rhs = ((div - div.mean()) / dt).ravel()
        if self.p_east is not None:
            rhs[(self.nx - 1)::self.nx] = self.p_east
        phi = self._poisson().solve(rhs).reshape(self.nx, self.ny)
        self.p += phi
        self.u[1:-1, :] -= dt * (phi[1:, :] - phi[:-1, :]) / self.h
        self.v[:, 1:-1] -= dt * (phi[:, 1:] - phi[:, :-1]) / self.h
        if getattr(self, "east_open", False):
            self.u[-1, :] = self.u[-1, :] - self.u[-1, :].mean()
        self.apply_bcs()

    def nusselt(self, order: int = 2) -> float:
        h = self.h
        T = self.T
        if order == 1:
            q = 2.0 * (self.T_hot - T[0, :]) / h
        else:
            q = (8.0 / 3.0 * self.T_hot - 3.0 * T[0, :]
                 + (1.0 / 3.0) * T[1, :]) / h
        return float(np.mean(q))

    def max_velocity(self) -> float:
        uc, vc = self.cell_velocity()
        return float(np.hypot(uc, vc).max())


def _auto_dt(h: float, Pr: float, safety: float = 0.5) -> float:
    return safety * h ** 2 / (4.0 * max(Pr, 1.0))


def run_case(nx: int, ny: int, Ra: float, Pr: float, *, t_final: float,
             dt: float | None = None, kappa: float = 0.8,
             window: int = 2000, tol: float = 1e-4) -> dict:
    solver = StdProjectCavity(nx, ny, Ra, Pr, kappa=kappa)
    h = solver.h
    if dt is None:
        dt = _auto_dt(h, Pr)
    t = 0.0
    step = 0
    nu_hist = []
    t0 = time.time()
    while t < t_final:
        solver.step(dt)
        t += dt
        step += 1
        nu = solver.nusselt()
        nu_hist.append(nu)
        if step % 500 == 0 and len(nu_hist) >= window:
            recent = np.array(nu_hist[-window:])
            drift = float(np.abs(recent[-1] - recent[0]) / max(abs(recent[-1]), 1e-12))
            if drift < tol:
                break
    elapsed = time.time() - t0
    return {
        "nx": nx, "ny": ny, "Ra": float(Ra), "Pr": float(Pr),
        "dt": dt, "t_final": t, "steps": step, "elapsed_s": elapsed,
        "nu": solver.nusselt(), "nu_order1": solver.nusselt(order=1),
        "max_velocity": solver.max_velocity(),
        "max_divergence": float(np.abs(solver.divergence()).max()),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ra", type=float, default=1e4)
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--t-final", type=float, default=2.0)
    args = ap.parse_args()
    ref = DEVAHLDAVIS_REF.get(args.Ra, 2.243)
    rec = run_case(args.nx, args.nx, args.Ra, 0.71, t_final=args.t_final)
    rel = abs(rec["nu"] - ref) / ref
    print(f"Ra={args.Ra:g} nx={args.nx} (nu=Pr, Ra*Pr*T, std projection)")
    print(f"  nu={rec['nu']:.4f} (ref {ref}) rel={rel*100:.2f}% "
          f"steps={rec['steps']} t={rec['t_final']:.3f} "
          f"elapsed={rec['elapsed_s']:.1f}s max|u|={rec['max_velocity']:.2f} "
          f"max_div={rec['max_divergence']:.2e}")
