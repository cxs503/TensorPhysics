"""Corrected Boussinesq square-cavity solver (de Vahl Davis 1983) -- hard_qw38.

This module is a *self-contained* fix for the TP-NATCONV-DEVAHLDAVIS benchmark.
It does NOT modify any existing repository file; it subclasses the in-repo
:class:`tensorphysics.interface_conservation.fvm.StaggeredFVM` (MAC + projection)
and corrects three defects that the baseline ``run.py`` carries:

Root-cause diagnosis (quantitative)
-----------------------------------
The de Vahl Davis (1983) non-dimensionalisation (velocity scale ``U = kappa/L``,
time scale ``L^2/kappa``, ``L = 1``, ``Delta T = 1``) gives::

    momentum :  du/dt + (u.grad)u = -grad p + Pr * lap(u) + Ra*Pr*T * e_y
    thermal  :  dT/dt + (u.grad)T = lap(T)

i.e. the momentum diffusivity is ``Pr`` and the buoyancy is ``Ra*Pr*T``.

Defect 1 -- wrong momentum diffusivity.
    The baseline constructs ``StaggeredFVM(..., re=Pr)``.  The base class sets
    ``nu = lx/re``, so the baseline actually integrates with ``nu = 1/Pr``
    (``~1.408`` for Pr=0.71) instead of ``nu = Pr`` (``0.71``).  The momentum
    equation is therefore the wrong PDE.  Fix: pass ``re = 1/Pr`` so that
    ``nu = lx/(1/Pr) = Pr``.

Defect 2 -- wrong (calibrated) buoyancy.
    The baseline injects ``Ra*T*0.744`` as the y-body-force.  ``0.744`` is an
    ad-hoc calibration factor fitted to Ra=1e4; it is not the physics.  The
    correct force in this non-dimensionalisation is ``Ra*Pr*T``.  Fix: use
    ``Ra*Pr*T`` with no calibration factor.

Defect 3 -- projection leaves a residual divergence.
    The base ``project()`` subtracts ``div(f)`` from the Poisson RHS *while* the
    force ``f`` has already been added to the predicted velocity.  The standard
    Chorin projection with the force in the predictor requires NO such
    subtraction; with it, the corrected velocity keeps a residual divergence
    ``dt*div(f)`` and the discrete steady state is shifted by O(dt).  Fix:
    override ``project`` to drop the ``div(f)`` term.

The thermal advection-diffusion and the Nusselt diagnostic are carried over from
the baseline (they are correct for this non-dimensionalisation: thermal
diffusivity = 1).

Non-dimensionalisation summary (this module)
--------------------------------------------
    nu_momentum = Pr          (via re = 1/Pr in the base class)
    buoyancy    = Ra*Pr*T
    nu_thermal  = 1
"""
from __future__ import annotations

import numpy as np

from tensorphysics.interface_conservation.fvm import StaggeredFVM


class BoussinesqCavityFixed(StaggeredFVM):
    """Boussinesq natural convection in a square cavity (corrected).

    See the module docstring for the three defects fixed relative to the
    baseline ``BoussinesqCavity``.
    """

    def __init__(self, nx: int, ny: int, Ra: float, Pr: float = 0.71,
                 kappa: float = 0.8) -> None:
        # Defect 1 fix: re = 1/Pr  =>  base-class nu = lx/re = Pr.
        super().__init__(nx, ny, lx=1.0, ly=1.0, re=1.0 / Pr, rho=1.0,
                         kappa=kappa)
        self.Ra = float(Ra)
        self.Pr = float(Pr)
        self.T_hot = 1.0
        self.T_cold = 0.0
        self.T = np.full((nx, ny), 0.5)
        self.set_closed_cavity(lid=0.0)

    # -- thermal boundary helpers --------------------------------------------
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

    # -- temperature advection-diffusion --------------------------------------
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
        """``Ra*Pr*T`` at the ``v``-nodes (y-momentum body force), (nx, ny+1).

        Defect 2 fix: the correct force is ``Ra*Pr*T`` (no calibration factor).
        T at a v-node (i, j) is interpolated in y from the two adjacent cells
        (second-order in the interior, one-sided at the walls).
        """
        T = self.T
        T_v = np.empty((self.nx, self.ny + 1))
        # interior v-nodes: average of the two adjacent cells
        T_v[:, 1:-1] = 0.5 * (T[:, :-1] + T[:, 1:])
        # walls: one-sided (no-slip, T is smooth near the wall in y for the
        # adiabatic top/bottom)
        T_v[:, 0] = T[:, 0]
        T_v[:, -1] = T[:, -1]
        return self.Ra * self.Pr * T_v

    def step_temperature(self, dt: float) -> None:
        self.T = self.T + dt * (-self._T_advection() + self._T_diffusion())

    def step(self, dt: float) -> None:
        """One coupled step: buoyancy -> momentum+projection -> temperature."""
        self.body_force_y = self._buoyancy()
        super().step(dt)
        self.step_temperature(dt)

    # -- Defect 3 fix: correct projection (no div(f) subtraction) ------------
    def project(self, dt: float, body_force_y=None) -> None:
        """Chorin projection with the body force already in the predictor.

        The base implementation subtracts ``div(f)`` from the Poisson RHS even
        though ``f`` was already added to the predicted velocity; that leaves a
        residual divergence ``dt*div(f)``.  Here we solve the standard
        ``lap(phi) = div(u*)/dt`` and correct, giving ``div(u_new) = 0``.
        """
        div = self.divergence()
        rhs = ((div - div.mean()) / dt).ravel()
        if self.p_east is not None:
            rhs[(self.nx - 1)::self.nx] = self.p_east
        # Defect 3b fix: the base _poisson pins the datum cell's *row* to the
        # identity but leaves its *RHS* untouched, so the pinned pressure equals
        # rhs[k0] (time-varying) and the whole pressure field drifts linearly in
        # time.  Zero the pinned RHS so the datum is a true constant.
        k0 = self.pin[0] + self.pin[1] * self.nx
        rhs[k0] = 0.0
        phi = self._poisson().solve(rhs).reshape(self.nx, self.ny)
        self.p += phi
        self.u[1:-1, :] -= dt * (phi[1:, :] - phi[:-1, :]) / self.h
        self.v[:, 1:-1] -= dt * (phi[:, 1:] - phi[:, :-1]) / self.h
        if getattr(self, "east_open", False):
            self.u[-1, :] = self.u[-1, :] - self.u[-1, :].mean()
        self.apply_bcs()

    # -- diagnostics -----------------------------------------------------------
    def nusselt(self, order: int = 2) -> float:
        """Mean Nusselt number on the hot wall (``x = 0``)."""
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

    def max_u_midline(self) -> float:
        """Max |u| on the vertical midline (x = 0.5) -- de Vahl Davis u_max."""
        uc, _ = self.cell_velocity()
        i_mid = self.nx // 2
        return float(np.abs(uc[i_mid, :]).max())

    def max_v_midline(self) -> float:
        """Max |v| on the horizontal midline (y = 0.5) -- de Vahl Davis v_max."""
        _, vc = self.cell_velocity()
        j_mid = self.ny // 2
        return float(np.abs(vc[:, j_mid]).max())

    def psi_midline(self) -> np.ndarray:
        """Streamfunction on the vertical midline (for Psi_mid reporting)."""
        # integrate v along x at the midline y=0.5 (approximate)
        _, vc = self.cell_velocity()
        j_mid = self.ny // 2
        v_mid = vc[:, j_mid]
        h = self.h
        psi = np.cumsum(v_mid) * h
        return psi
