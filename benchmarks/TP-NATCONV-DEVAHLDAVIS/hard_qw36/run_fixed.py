#!/usr/bin/env python3
"""Standalone run script for TP-NATCONV-DEVAHLDAVIS with the Boussinesq fix.

This script uses the corrected BoussinesqCavity class directly, without
monkey-patching the original run.py.

Fixes:
1. Reynolds number: re = 1/Pr (so nu = Pr, matching Boussinesq)
2. Buoyancy: Ra*Pr*T at v-nodes (correct Boussinesq y-momentum source)
3. Temperature at v-nodes: properly interpolated from cell-centered T
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorphysics.interface_conservation.fvm import StaggeredFVM  # noqa: E402

# de Vahl Davis (1983) reference: mean Nusselt number on the hot wall, Pr=0.71
DEVAHLDAVIS_REF = {
    1e4: 2.243,
    1e5: 4.519,
    1e6: 8.800,
}


class BoussinesqCavityFixed(StaggeredFVM):
    """Corrected Boussinesq natural convection solver."""

    def __init__(self, nx: int, ny: int, Ra: float, Pr: float = 0.71,
                 kappa: float = 0.8) -> None:
        # FIX 1: re = 1/Pr so that nu = lx/re = Pr (Boussinesq diffusion coeff)
        super().__init__(nx, ny, lx=1.0, ly=1.0, re=1.0 / Pr, rho=1.0,
                         kappa=kappa)
        self.Ra = float(Ra)
        self.Pr = float(Pr)
        self.T_hot = 1.0
        self.T_cold = 0.0
        self.T = np.full((nx, ny), 0.5)
        self.set_closed_cavity(lid=0.0)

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
        """FIX 2 & 3: Ra*Pr*T at v-nodes (correct Boussinesq buoyancy).

        The Boussinesq y-momentum equation is:
            dv/dt = ... + Ra*Pr*T
        The base solver adds body_force_y directly to dv/dt, so we need
        body_force_y = Ra*Pr*T.

        FIX 3: Temperature at v-nodes must be properly interpolated from
        cell-centered T. v-nodes are at y=j*h, cell centers at y=(j+0.5)*h.
        For adiabatic walls (dT/dy=0), T_v[:,0] = T[:,0] and T_v[:,ny] = T[:,ny-1].
        For inner v-nodes, T_v[:,j] = 0.5*(T[:,j-1] + T[:,j]).
        """
        T_v = np.empty((self.nx, self.ny + 1))
        # South wall (j=0, adiabatic): T at y=0 equals T at first cell center
        T_v[:, 0] = self.T[:, 0]
        # Inner v-nodes (j=1..ny-1): average of adjacent cell centers
        T_v[:, 1:-1] = 0.5 * (self.T[:, :-1] + self.T[:, 1:])
        # North wall (j=ny, adiabatic): T at y=1 equals T at last cell center
        T_v[:, -1] = self.T[:, -1]
        # FIX: Ra * Pr * T (not Ra * T * 0.744)
        return self.Ra * self.Pr * T_v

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


def run_case(nx: int, ny: int, Ra: float, Pr: float, *, t_final: float,
             dt: float | None = None) -> dict:
    """Run one (Ra, grid) case to steady state and return the measured record."""
    solver = BoussinesqCavityFixed(nx, ny, Ra, Pr)
    h = solver.h
    if dt is None:
        dt = _auto_dt(h, Pr)
    t = 0.0
    step = 0
    nu_hist = []
    t0 = time.time()
    # steady-state window: Nu must settle to < 1e-4 relative change over 2000 steps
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
    elapsed = time.time() - t0
    nu = solver.nusselt()
    return {
        "nx": nx, "ny": ny, "Ra": float(Ra), "Pr": float(Pr),
        "dt": dt, "t_final": t, "steps": step, "elapsed_s": elapsed,
        "nu": nu, "nu_order1": solver.nusselt(order=1),
        "nu_history": nu_hist[:: max(1, step // 200)],
        "max_velocity": solver.max_velocity(),
        "max_divergence": solver.max_divergence(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TP-NATCONV-DEVAHLDAVIS with fix")
    ap.add_argument("--Ra", type=float, default=1e4)
    ap.add_argument("--Pr", type=float, default=0.71)
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--ny", type=int, default=None)
    ap.add_argument("--t-final", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    ny = args.ny or args.nx

    ref = DEVAHLDAVIS_REF.get(args.Ra)
    if ref is None:
        ref = min(DEVAHLDAVIS_REF.values(), key=lambda v: abs(v - args.Ra))

    rec = run_case(args.nx, ny, args.Ra, args.Pr, t_final=args.t_final,
                   dt=args.dt)
    rel = abs(rec["nu"] - ref) / abs(ref)

    out = {
        "case": "TP-NATCONV-DEVAHLDAVIS",
        "Ra": args.Ra, "Pr": args.Pr, "grid": [args.nx, ny],
        "ref_nu": ref, "got_nu": rec["nu"],
        "rel_error": rel, "within_tol": rel <= 0.03,
        "run": {k: v for k, v in rec.items() if k != "T" and k != "u" and k != "v"},
    }
    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "results_fixed.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "run"}, indent=2))
    print(f"  steps={rec['steps']}  t={rec['t_final']:.3f}  elapsed={rec['elapsed_s']:.1f}s  max|u|={rec['max_velocity']:.2f}")
    print(f"  Nu={rec['nu']:.4f}  ref={ref}  rel_err={rel*100:.2f}%  {'PASS' if rel <= 0.03 else 'FAIL'}")


if __name__ == "__main__":
    main()
