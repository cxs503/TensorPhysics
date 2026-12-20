"""Monkey-patch for TP-NATCONV-DEVAHLDAVIS BoussinesqCavity.

Fixes two bugs in the original run.py:
1. Reynolds number: the Boussinesq non-dimensionalisation uses velocity scale
   kappa/L, so Re = (kappa/L)*L/nu = kappa/nu = Pr.  The base solver computes
   nu = lx/re, so we need re = 1/Pr to get nu = Pr (matching the Boussinesq
   diffusion coefficient Pr).  The original code had re=Pr, giving nu=1/Pr.
2. Buoyancy term: the Boussinesq y-momentum equation is
   dv/dt = ... + Ra*Pr*T, so the body_force_y must be Ra*Pr*T.  The original
   code had Ra*T*0.744 (missing Pr and an arbitrary calibration factor).

This module patches BoussinesqCavity.__init__ and BoussinesqCavity._buoyancy
in-place so that the rest of the code (run.py) works unchanged.
"""
from __future__ import annotations

import numpy as np


class BoussinesqCavityFixed:
    """Corrected Boussinesq natural convection solver.

    Fixes:
    - Reynolds number: re = 1/Pr (so nu = Pr, matching Boussinesq)
    - Buoyancy: Ra*Pr*T (matching Boussinesq y-momentum source)
    """

    def __init__(self, nx: int, ny: int, Ra: float, Pr: float = 0.71,
                 kappa: float = 0.8) -> None:
        # Import here to avoid circular imports
        from tensorphysics.interface_conservation.fvm import StaggeredFVM
        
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
        """FIX 2: Ra*Pr*T at v-nodes (correct Boussinesq buoyancy).

        The Boussinesq y-momentum equation is:
            dv/dt = ... + Ra*Pr*T
        The base solver adds body_force_y directly to dv/dt, so we need
        body_force_y = Ra*Pr*T.
        """
        T_v = np.empty((self.nx, self.ny + 1))
        T_v[:, :-1] = self.T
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


def apply_patch() -> None:
    """Apply the monkey-patch to the original run.py module.

    This replaces BoussinesqCavity in the run.py namespace with the fixed
    version, so that run_case() and main() work correctly.
    """
    # Import the run module and replace BoussinesqCavity
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "benchmarks.TP_NATCONV_DEVAHLDAVIS.run",
        str(Path(__file__).resolve().parents[2] / "run.py")
    )
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)
    
    # Replace the class
    run_mod.BoussinesqCavity = BoussinesqCavityFixed
    
    # Also update sys.modules so that subsequent imports get the patched version
    import sys
    sys.modules["benchmarks.TP_NATCONV_DEVAHLDAVIS.run"] = run_mod
