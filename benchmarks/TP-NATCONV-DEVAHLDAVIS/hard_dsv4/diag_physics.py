#!/usr/bin/env python3
"""Diagnostic: isolate the physics errors in the de Vahl Davis BoussinesqCavity.

Three candidate fixes are tested independently (each is a pure subclass that
overrides one aspect; the base ``StaggeredFVM`` is untouched):

  FIX-A  momentum diffusion ``nu = Pr`` (base solver ``re = 1/Pr``)
  FIX-B  buoyancy ``Ra*Pr*T`` (drop the hardcoded 0.744 calibration)
  FIX-C  temperature interpolated at the ``v``-nodes (0.5*(T[j-1]+T[j]))

The de Vahl Davis (1983) non-dimensionalisation (velocity scale kappa/L) is::

    du/dt + (u.grad)u = -grad p + Pr lap(u) + Ra*Pr*T e_y
    dT/dt + (u.grad)T = lap(T)

so the base solver's ``nu`` (momentum diffusivity) must equal ``Pr`` and the
y-momentum body force must equal ``Ra*Pr*T``.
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


class FixedCavity(StaggeredFVM):
    """Boussinesq cavity with the corrected de Vahl Davis physics.

    ``re = 1/Pr`` so that ``nu = Pr``; buoyancy ``Ra*Pr*T`` (no calibration);
    ``T`` interpolated at the ``v``-nodes.
    """

    def __init__(self, nx: int, ny: int, Ra: float, Pr: float = 0.71,
                 kappa: float = 0.8, fix_nu: bool = True,
                 fix_buoy: bool = True, fix_tv: bool = True) -> None:
        re = 1.0 / Pr if fix_nu else Pr
        super().__init__(nx, ny, lx=1.0, ly=1.0, re=re, rho=1.0, kappa=kappa)
        self.Ra = float(Ra)
        self.Pr = float(Pr)
        self.T_hot = 1.0
        self.T_cold = 0.0
        self.T = np.full((nx, ny), 0.5)
        self.set_closed_cavity(lid=0.0)
        self._fix_nu = fix_nu
        self._fix_buoy = fix_buoy
        self._fix_tv = fix_tv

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
        """``Ra*Pr*T`` at the ``v``-nodes (y-momentum body force), (nx, ny+1)."""
        T_v = np.empty((self.nx, self.ny + 1))
        if self._fix_tv:
            # v-node at y=j*h sits between cells j-1 (below) and j (above)
            T_v[:, 1:-1] = 0.5 * (self.T[:, :-1] + self.T[:, 1:])
            T_v[:, 0] = self.T[:, 0]          # bottom wall: mirror ghost
            T_v[:, -1] = self.T[:, -1]        # top wall: mirror ghost
        else:
            T_v[:, :-1] = self.T
            T_v[:, -1] = self.T[:, -1]
        if self._fix_buoy:
            return self.Ra * self.Pr * T_v
        return self.Ra * T_v * 0.744

    def step_temperature(self, dt: float) -> None:
        self.T = self.T + dt * (-self._T_advection() + self._T_diffusion())

    def step(self, dt: float) -> None:
        self.body_force_y = self._buoyancy()
        super().step(dt)
        self.step_temperature(dt)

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
             fix_nu: bool, fix_buoy: bool, fix_tv: bool,
             dt: float | None = None, kappa: float = 0.8,
             window: int = 2000, tol: float = 1e-4) -> dict:
    solver = FixedCavity(nx, ny, Ra, Pr, kappa=kappa,
                         fix_nu=fix_nu, fix_buoy=fix_buoy, fix_tv=fix_tv)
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
        "fix_nu": fix_nu, "fix_buoy": fix_buoy, "fix_tv": fix_tv,
        "dt": dt, "t_final": t, "steps": step, "elapsed_s": elapsed,
        "nu": solver.nusselt(), "nu_order1": solver.nusselt(order=1),
        "max_velocity": solver.max_velocity(), "nu_tail": nu_hist[-1],
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ra", type=float, default=1e4)
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--t-final", type=float, default=2.0)
    ap.add_argument("--fix-nu", action="store_true", default=True)
    ap.add_argument("--no-fix-nu", dest="fix_nu", action="store_false")
    ap.add_argument("--fix-buoy", action="store_true", default=True)
    ap.add_argument("--no-fix-buoy", dest="fix_buoy", action="store_false")
    ap.add_argument("--fix-tv", action="store_true", default=True)
    ap.add_argument("--no-fix-tv", dest="fix_tv", action="store_false")
    args = ap.parse_args()

    ref = DEVAHLDAVIS_REF.get(args.Ra, 2.243)
    rec = run_case(args.nx, args.nx, args.Ra, 0.71, t_final=args.t_final,
                   fix_nu=args.fix_nu, fix_buoy=args.fix_buoy, fix_tv=args.fix_tv)
    rel = abs(rec["nu"] - ref) / ref
    print(f"Ra={args.Ra:g} nx={args.nx} fix_nu={args.fix_nu} "
          f"fix_buoy={args.fix_buoy} fix_tv={args.fix_tv}")
    print(f"  nu={rec['nu']:.4f} (ref {ref}) rel={rel*100:.2f}% "
          f"steps={rec['steps']} t={rec['t_final']:.3f} "
          f"elapsed={rec['elapsed_s']:.1f}s max|u|={rec['max_velocity']:.2f}")
