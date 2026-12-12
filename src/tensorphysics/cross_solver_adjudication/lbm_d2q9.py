"""D2Q9 BGK lattice Boltzmann solver for 2D incompressible Navier-Stokes.

Real solver (no reference data anywhere in this module): a square cavity
[0,1]x[0,1] with no-slip walls and a top lid translating at ``u_lid``
(lattice units).  This is the canonical lid-driven-cavity benchmark
(Ghia, Ghia & Shin 1982) discretised with:

* D2Q9 lattice, single-relaxation BGK collision,
* half-way bounce-back on the three stationary walls,
* half-way bounce-back + momentum (velocity) correction on the moving lid,
* physical scaling: ``u_phys = u_lat * dx/dt`` with ``dt = dx * u_lid_lat /
  u_lid_phys`` so that the lattice kinematic viscosity is
  ``nu_lat = nu_phys * u_lid_lat / u_lid_phys``.

Streaming convention: ``fnew[i, x] = fcoll[i, x - c_i]`` (a population in
direction ``c_i`` at node ``x`` arrives at node ``x + c_i``).  At a wall node
the populations whose source node lies outside the domain are unknown after
streaming and are recovered by half-way bounce-back
``fnew[i, x_w] = feq[i, x_w] - f[opp(i), x_w]`` (zero wall velocity for the
stationary walls).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["LBM2D", "C", "W", "OPP", "CS2"]

# D2Q9 lattice velocities (row i = direction i) and weights
C = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
    dtype=np.float64,
)
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPP = np.array([0, 3, 4, 1, 2, 8, 7, 6, 5])
CS2 = 1.0 / 3.0


@dataclass
class LBM2D:
    """D2Q9 BGK LBM on an (nx x ny) node grid spanning [0,1]x[0,1].

    Parameters
    ----------
    nx, ny:
        Number of lattice nodes in x and y (boundary nodes included).
    nu:
        Kinematic viscosity in *lattice* units.  tau = nu + 1/2.
    u_lid:
        Lid velocity in lattice units (x-direction, top wall).
    """

    nx: int = 65
    ny: int = 65
    nu: float = 0.001
    u_lid: float = 0.1
    f: np.ndarray = field(init=False, repr=False)
    rho: np.ndarray = field(init=False, repr=False)
    u: np.ndarray = field(init=False, repr=False)
    v: np.ndarray = field(init=False, repr=False)
    t: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.rho = np.ones((self.nx, self.ny))
        self.u = np.zeros((self.nx, self.ny))
        self.v = np.zeros((self.nx, self.ny))
        self.f = self._feq(self.rho, self.u, self.v)
        self.t = 0

    # ------------------------------------------------------------------
    @property
    def tau(self) -> float:
        return self.nu + 0.5

    def _feq(self, rho, u, v):
        """Second-order equilibrium; rho/u/v scalar or (nx,ny) arrays."""
        cu = C[:, 0, None, None] * u + C[:, 1, None, None] * v
        usq = u * u + v * v
        return W[:, None, None] * rho * (
            1.0 + cu / CS2 + 0.5 * cu * cu / CS2**2 - 0.5 * usq / CS2
        )

    def _macro(self):
        f = self.f
        rho = f.sum(axis=0)
        u = (f[1] + f[5] + f[8] - f[3] - f[6] - f[7]) / rho
        v = (f[2] + f[5] + f[6] - f[4] - f[7] - f[8]) / rho
        return rho, u, v

    # ------------------------------------------------------------------
    def step(self) -> None:
        """One BGK collision + streaming + boundary step."""
        f = self.f
        # --- macroscopic from current populations
        rho, u, v = self._macro()

        # --- BGK collision
        feq = self._feq(rho, u, v)
        s = 1.0 / self.tau
        fcoll = f - s * (f - feq)

        # --- streaming: fnew[i, x] = fcoll[i, x - c_i]
        fnew = np.empty_like(fcoll)
        for i in range(9):
            cx, cy = int(C[i, 0]), int(C[i, 1])
            fnew[i] = np.roll(np.roll(fcoll[i], cx, axis=0), cy, axis=1)

        # --- boundaries: half-way bounce-back (zero wall velocity).
        # Unknown after streaming at a wall = populations whose source node
        # (x_w - c_i) is outside the domain; recovered from the opposite
        # (known, interior-pointing) population:
        #   left   x=0 : unknown {1,5,8}  partners {3,8,5}
        #   right  x=1 : unknown {3,6,7}  partners {1,7,6}
        #   bottom y=0 : unknown {2,5,6}  partners {4,8,7}
        #   top    y=1 : unknown {4,7,8}  partners {2,6,5}
        feq0 = W[:, None, None] * rho  # equilibrium at zero wall velocity

        fnew[1, 0, :] = feq0[1, 0, :] - f[3, 0, :]
        fnew[5, 0, :] = feq0[5, 0, :] - f[8, 0, :]
        fnew[8, 0, :] = feq0[8, 0, :] - f[5, 0, :]
        fnew[3, -1, :] = feq0[3, -1, :] - f[1, -1, :]
        fnew[6, -1, :] = feq0[6, -1, :] - f[7, -1, :]
        fnew[7, -1, :] = feq0[7, -1, :] - f[6, -1, :]
        fnew[2, :, 0] = feq0[2, :, 0] - f[4, :, 0]
        fnew[5, :, 0] = feq0[5, :, 0] - f[8, :, 0]
        fnew[6, :, 0] = feq0[6, :, 0] - f[7, :, 0]
        fnew[4, :, -1] = feq0[4, :, -1] - f[2, :, -1]
        fnew[7, :, -1] = feq0[7, :, -1] - f[6, :, -1]
        fnew[8, :, -1] = feq0[8, :, -1] - f[5, :, -1]

        # --- moving lid: momentum correction imposing u = (u_lid, 0).
        # delta_f_i = w_i * rho * (c_i . (u_target - u_actual)) / cs2 changes
        # the momentum by exactly (u_target - u_actual) and the mass by zero
        # (sum_i w_i c_i = 0, sum_i w_i c_i c_j = cs2 delta_ij).
        if self.u_lid != 0.0:
            row = fnew[:, :, -1].sum(axis=0)
            u_row = (
                fnew[1, :, -1] + fnew[5, :, -1] + fnew[8, :, -1]
                - fnew[3, :, -1] - fnew[6, :, -1] - fnew[7, :, -1]
            ) / row
            v_row = (
                fnew[2, :, -1] + fnew[5, :, -1] + fnew[6, :, -1]
                - fnew[4, :, -1] - fnew[7, :, -1] - fnew[8, :, -1]
            ) / row
            du = self.u_lid - u_row
            dv = -v_row
            for i in range(9):
                fnew[i, :, -1] += W[i] * row * (C[i, 0] * du + C[i, 1] * dv) / CS2

        self.f = fnew
        self.t += 1

    # ------------------------------------------------------------------
    def run(self, n_steps: int, progress: bool = False) -> None:
        for k in range(n_steps):
            self.step()
            if progress and (k + 1) % 1000 == 0:
                print(f"  step {k + 1}/{n_steps}", flush=True)

    def macro(self) -> None:
        """Refresh (rho, u, v) attributes from the populations."""
        self.rho, self.u, self.v = self._macro()

    def centerline(self):
        """Return (u along x=0.5, v along y=0.5) sampled at node indices."""
        self.macro()
        ic = self.nx // 2
        jc = self.ny // 2
        return self.u[ic, :].copy(), self.v[:, jc].copy()

    def divergence(self) -> float:
        """Max |du/dx + dv/dy| over the interior (central differences)."""
        self.macro()
        u, v = self.u, self.v
        du_dx = (u[2:, 1:-1] - u[:-2, 1:-1]) / 2.0
        dv_dy = (v[1:-1, 2:] - v[1:-1, :-2]) / 2.0
        return float(np.max(np.abs(du_dx + dv_dy)))

    def mass(self) -> float:
        self.macro()
        return float(self.rho.sum())
