#!/usr/bin/env python3
"""Test different buoyancy formulations for TP-NATCONV-DEVAHLDAVIS.

This script tests different combinations of Reynolds number and buoyancy term
to find the correct formulation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorphysics.interface_conservation.fvm import StaggeredFVM  # noqa: E402


class BoussinesqCavityTest(StaggeredFVM):
    """Test Boussinesq natural convection solver with configurable parameters."""

    def __init__(self, nx: int, ny: int, Ra: float, Pr: float = 0.71,
                 kappa: float = 0.8, re_val: float = None,
                 buoyancy_factor: float = None) -> None:
        # Use provided re_val or default to 1/Pr
        if re_val is None:
            re_val = 1.0 / Pr
        super().__init__(nx, ny, lx=1.0, ly=1.0, re=re_val, rho=1.0,
                         kappa=kappa)
        self.Ra = float(Ra)
        self.Pr = float(Pr)
        self.T_hot = 1.0
        self.T_cold = 0.0
        self.T = np.full((nx, ny), 0.5)
        self.set_closed_cavity(lid=0.0)
        self.buoyancy_factor = buoyancy_factor if buoyancy_factor is not None else Pr

    def _T_ghost_x(self) -> np.ndarray:
        """Dirichlet (linear extrapolation) on hot/cold side walls."""
        g = np.empty((self.nx + 2, self.ny))
        g[1:-1, :] = self.T
        g[0, :] = 2.0 * self.T_hot - self.T[0, :]
        g[-1, :] = 2.0 * self.T_cold - self.T[-1, :]
        return g

    def _T_ghost_y(self) -> np.ndarray:
        """Adiabatic (mirror) on top/bottom walls."""
        g = np.empty((self.nx, self.ny + 2))
        g[:, 1:-1] = self.T
        g[:, 0] = self.T[:, 0]
        g[:, -1] = self.T[:, -1]
        return g

    def _T_advection(self) -> np.ndarray:
        """Advective flux div(u T) per cell (MAC face reconstruction)."""
        h = self.h
        Tgx = self._T_ghost_x()
        Tgy = self._T_ghost_y()

        # x-faces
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

        # y-faces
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
        """Second-order Laplacian of T (ghost-cell closed)."""
        h = self.h
        Tgx = self._T_ghost_x()
        Tgy = self._T_ghost_y()
        d2x = (Tgx[2:, :] - 2.0 * Tgx[1:-1, :] + Tgx[:-2, :]) / h ** 2
        d2y = (Tgy[:, 2:] - 2.0 * Tgy[:, 1:-1] + Tgy[:, :-2]) / h ** 2
        return d2x + d2y

    def _buoyancy(self) -> np.ndarray:
        """Buoyancy term with configurable factor."""
        T_v = np.empty((self.nx, self.ny + 1))
        T_v[:, 0] = self.T[:, 0]
        T_v[:, 1:-1] = 0.5 * (self.T[:, :-1] + self.T[:, 1:])
        T_v[:, -1] = self.T[:, -1]
        return self.Ra * self.buoyancy_factor * T_v

    def step_temperature(self, dt: float) -> None:
        """Advance T by one explicit advection-diffusion step."""
        self.T = self.T + dt * (-self._T_advection() + self._T_diffusion())

    def step(self, dt: float) -> None:
        """One coupled step: buoyancy -> momentum+projection -> temperature."""
        self.body_force_y = self._buoyancy()
        super().step(dt)
        self.step_temperature(dt)

    def nusselt(self, order: int = 2) -> float:
        """Mean Nusselt number on the hot wall (x = 0)."""
        h = self.h
        T = self.T
        if order == 1:
            q = 2.0 * (self.T_hot - T[0, :]) / h
        else:
            q = (8.0 / 3.0 * self.T_hot - 3.0 * T[0, :]
                 + (1.0 / 3.0) * T[1, :]) / h
        return float(np.mean(q))

    def max_velocity(self) -> float:
        """Peak cell-centre speed."""
        uc, vc = self.cell_velocity()
        return float(np.hypot(uc, vc).max())


def _auto_dt(h: float, Pr: float, safety: float = 0.5) -> float:
    """Explicit diffusion-limited time step."""
    return safety * h ** 2 / (4.0 * max(Pr, 1.0))


def run_test(nx: int, ny: int, Ra: float, Pr: float, *, t_final: float,
             dt: float | None = None, re_val: float = None,
             buoyancy_factor: float = None) -> dict:
    """Run one test case."""
    solver = BoussinesqCavityTest(nx, ny, Ra, Pr, re_val=re_val,
                                   buoyancy_factor=buoyancy_factor)
    h = solver.h
    if dt is None:
        dt = _auto_dt(h, Pr)
    t = 0.0
    step = 0
    nu_hist = []
    t0 = __import__('time').time()
    window = 2000
    while t < t_final:
        solver.step(dt)
        t += dt
        step += 1
        nu = solver.nusselt()
        nu_hist.append(nu)
        if step % 500 == 0:
            if len(nu_hist) >= window:
                recent = np.array(nu_hist[-window:])
                drift = float(np.abs(recent[-1] - recent[0]) / max(abs(recent[-1]), 1e-12))
                if drift < 1e-4:
                    break
    elapsed = __import__('time').time() - t0
    nu = solver.nusselt()
    return {
        "nx": nx, "ny": ny, "Ra": float(Ra), "Pr": float(Pr),
        "dt": dt, "t_final": t, "steps": step, "elapsed_s": elapsed,
        "nu": nu, "max_velocity": solver.max_velocity(),
        "nu_history": nu_hist[:: max(1, step // 200)],
    }


def main() -> None:
    Ra = 1e4
    Pr = 0.71
    nx, ny = 64, 64
    ref_nu = 2.243
    
    # Test different combinations
    tests = [
        ("Original: re=Pr, buoy=Ra*T*0.744", Pr, Ra * 0.744),
        ("Fix1: re=1/Pr, buoy=Ra*Pr", 1/Pr, Pr),
        ("Fix2: re=1/Pr, buoy=Ra*T*0.744", 1/Pr, 0.744),
        ("Fix3: re=1/Pr, buoy=Ra", 1/Pr, 1.0),
        ("Fix4: re=Pr, buoy=Ra*Pr", Pr, Pr),
    ]
    
    for name, re_val, buoy_factor in tests:
        rec = run_test(nx, ny, Ra, Pr, t_final=5.0, re_val=re_val,
                       buoyancy_factor=buoy_factor)
        rel = abs(rec["nu"] - ref_nu) / abs(ref_nu)
        print(f"{name}:")
        print(f"  re={re_val:.4f}, buoy_factor={buoy_factor:.4f}")
        print(f"  Nu={rec['nu']:.4f}, ref={ref_nu}, rel_err={rel*100:.2f}%")
        print(f"  max|u|={rec['max_velocity']:.2f}, steps={rec['steps']}")
        print()


if __name__ == "__main__":
    main()
