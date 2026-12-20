"""One-factor-at-a-time diagnosis for the isolated Hard-H7 repair."""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_SPEC = importlib.util.spec_from_file_location("_hard_step5_solver", _HERE.with_name("solver.py"))
_SOLVER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SOLVER)
Legacy = _SOLVER.BoussinesqCavity
Corrected = _SOLVER.CorrectedCavity
_auto_dt = _SOLVER._auto_dt


class Variant(Legacy):
    def __init__(self, nx, ny, Ra, Pr=0.71, *, fix_nu=False,
                 fix_buoyancy=False, fix_projection=False, fix_v_wall=False,
                 kappa=0.8):
        super().__init__(nx, ny, Ra, Pr, kappa=kappa)
        self.fix_nu = fix_nu
        self.fix_buoyancy = fix_buoyancy
        self.fix_projection = fix_projection
        self.fix_v_wall = fix_v_wall
        if fix_nu:
            self.re = 1.0 / Pr
            self.nu = Pr

    def _buoyancy(self):
        if not self.fix_buoyancy:
            return super()._buoyancy()
        T_v = np.empty((self.nx, self.ny + 1))
        T_v[:, 1:-1] = 0.5 * (self.T[:, :-1] + self.T[:, 1:])
        T_v[:, 0] = self.T[:, 0]
        T_v[:, -1] = self.T[:, -1]
        return self.Ra * self.Pr * T_v

    def project(self, dt, body_force_y=None):
        if not self.fix_projection:
            return super().project(dt, body_force_y=body_force_y)
        div = self.divergence()
        rhs = ((div - div.mean()) / dt).ravel()
        phi = self._poisson().solve(rhs).reshape(self.nx, self.ny)
        self.p += phi
        self.u[1:-1, :] -= dt * (phi[1:, :] - phi[:-1, :]) / self.h
        self.v[:, 1:-1] -= dt * (phi[:, 1:] - phi[:, :-1]) / self.h
        self.apply_bcs()

    def step(self, dt):
        if not self.fix_v_wall:
            return super().step(dt)
        self.body_force_y = self._buoyancy()
        Corrected._momentum_step(self, dt)
        self.project(dt, body_force_y=self.body_force_y)
        self.step_temperature(dt)


def run(nx, Ra, Pr, flags, t_final=2.0):
    s = Variant(nx, nx, Ra, Pr, **flags)
    dt = _auto_dt(s.h, Pr)
    hist = []
    t0 = time.time()
    for step in range(1, int(np.ceil(t_final / dt)) + 1):
        s.step(dt)
        hist.append(s.nusselt())
        if step >= 2000 and step % 500 == 0:
            if np.ptp(hist[-2000:]) / abs(hist[-1]) < 1e-5:
                break
    uc, vc = s.cell_velocity()
    return {
        "flags": flags, "nx": nx, "Ra": Ra, "steps": step,
        "t_final": step * dt, "elapsed_s": time.time() - t0,
        "nu": s.nusselt(), "nu_order1": s.nusselt(order=1),
        "nu_last_window_ptp": float(np.ptp(hist[-2000:])),
        "u_max": float(np.hypot(uc, vc).max()),
        "max_divergence": s.max_divergence(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nx", type=int, default=32)
    p.add_argument("--Ra", type=float, default=1e4)
    p.add_argument("--Pr", type=float, default=0.71)
    p.add_argument("--t-final", type=float, default=2.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cases = {
        "legacy": {},
        "nu_only": {"fix_nu": True},
        "buoyancy_only": {"fix_buoyancy": True},
        "projection_only": {"fix_projection": True},
        "v_wall_only": {"fix_v_wall": True},
        "all_three_without_v_wall": {"fix_nu": True, "fix_buoyancy": True, "fix_projection": True},
        "all_four": {"fix_nu": True, "fix_buoyancy": True, "fix_projection": True, "fix_v_wall": True},
    }
    rows = []
    for name, flags in cases.items():
        row = {"name": name, **run(args.nx, args.Ra, args.Pr, flags, args.t_final)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
