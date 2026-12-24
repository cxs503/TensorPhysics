"""Isolated repair for TP-NATCONV-DEVAHLDAVIS (Hard H7, step-5).

This module deliberately lives under ``benchmarks/.../hard_step5`` and does not
modify the shared benchmark.  It repairs four concrete defects in the legacy
MAC extension while retaining its discretisation:

* ``StaggeredFVM.re`` is a Reynolds number, so the thermal-diffusion scaling
  requires ``re = 1/Pr`` (``nu = Pr``), not ``re = Pr``;
* in the same scaling the buoyancy source is ``Ra*Pr*theta`` and must be
  interpolated to vertical MAC faces from the two adjacent cell centres;
* projection must remove the divergence of the *complete* provisional velocity.
  The legacy call subtracted ``div(buoyancy)`` from the Poisson right-hand side
  even though buoyancy had already been added to that velocity;
* the base solver's ``v`` diffusion stencil copies the edge value into the side
  wall ghost cell.  For a no-slip tangential velocity the ghost must be its
  negative.  The legacy choice silently imposed free-slip side walls on ``v``.

The public :class:`CorrectedCavity` is opt-in.  Importing this module has no
side effects on the shared benchmark.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

_LEGACY_RUN = Path(__file__).resolve().parents[1] / "run.py"
_SPEC = importlib.util.spec_from_file_location("_hard_step5_legacy_run", _LEGACY_RUN)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover - defensive
    raise ImportError(f"cannot load legacy benchmark from {_LEGACY_RUN}")
_LEGACY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_LEGACY)
BoussinesqCavity = _LEGACY.BoussinesqCavity
_auto_dt = _LEGACY._auto_dt

REFERENCE_NU = {1.0e4: 2.243, 1.0e5: 4.519, 1.0e6: 8.800}


class CorrectedCavity(BoussinesqCavity):
    """Correctly scaled MAC/Boussinesq cavity, isolated from the shared runner."""

    def __init__(self, nx: int, ny: int, Ra: float, Pr: float = 0.71,
                 kappa: float = 0.8) -> None:
        # StaggeredFVM defines nu = 1/re.  With velocity scale kappa/L and time
        # scale L^2/kappa, the momentum diffusivity is Pr.
        super().__init__(nx, ny, Ra, Pr, kappa=kappa)
        self.re = 1.0 / float(Pr)
        self.nu = float(Pr)

    def _buoyancy(self) -> np.ndarray:
        """Return ``Ra*Pr*theta`` on vertical MAC faces.

        ``v[i,j]`` is at ``((i+1/2)h, jh)``.  Interior face values are the
        average of the adjacent temperature cell centres.  Boundary values are
        immaterial because no-slip fixes the boundary normal velocity, but a
        one-sided value is supplied for shape completeness.
        """
        T_v = np.empty((self.nx, self.ny + 1), dtype=float)
        T_v[:, 1:-1] = 0.5 * (self.T[:, :-1] + self.T[:, 1:])
        T_v[:, 0] = self.T[:, 0]
        T_v[:, -1] = self.T[:, -1]
        return self.Ra * self.Pr * T_v

    def _momentum_step(self, dt: float) -> None:
        """Base MAC momentum update with the no-slip ``v`` ghost corrected."""
        self.apply_bcs()
        h, nu = self.h, self.nu
        u, v = self.u, self.v

        # u momentum (unchanged from StaggeredFVM)
        ue = 0.5 * (u[1:-1, :] + u[2:, :])
        uw = 0.5 * (u[:-2, :] + u[1:-1, :])
        ue_a = self._blend(ue, u[1:-1, :], u[2:, :])
        uw_a = self._blend(uw, u[1:-1, :], u[:-2, :])
        i = np.arange(self.nx + 1)
        im = np.clip(i - 1, 0, self.nx - 1)
        ic = np.clip(i, 0, self.nx - 1)
        v_face = 0.5 * (v[im, :] + v[ic, :])
        vtop = v_face[1:-1, 1:]
        vbot = v_face[1:-1, :-1]
        gg = self._u_ghost_y()
        ubot_c, ubot_u = gg[1:-1, 0:self.ny], gg[1:-1, 1:self.ny + 1]
        utop_c, utop_u = gg[1:-1, 1:self.ny + 1], gg[1:-1, 2:self.ny + 2]
        ubot_avg = 0.5 * (ubot_c + ubot_u)
        utop_avg = 0.5 * (utop_c + utop_u)
        ubot_a = self._blend(vbot, ubot_c, ubot_u)
        utop_a = self._blend(vtop, utop_c, utop_u)
        div_u = ((ue * ue_a - uw * uw_a) + (vtop * utop_a - vbot * ubot_a)) / h
        d2x = (u[2:, :] - 2.0 * u[1:-1, :] + u[:-2, :]) / h ** 2
        d2y = (gg[:, 2:] - 2.0 * gg[:, 1:-1] + gg[:, :-2]) / h ** 2
        d2y = d2y[1:-1, :]
        u_new = u.copy()
        u_new[1:-1, :] += dt * (-div_u + nu * (d2x + d2y))

        # v momentum: same as StaggeredFVM except ghost(v) = -v at side walls.
        vn = 0.5 * (v[:, 1:-1] + v[:, 2:])
        vs = 0.5 * (v[:, :-2] + v[:, 1:-1])
        vn_a = self._blend(vn, v[:, 1:-1], v[:, 2:])
        vs_a = self._blend(vs, v[:, :-2], v[:, 1:-1])
        uvn = self._u_at_vnode()
        uR = uvn[1:, 1:-1]
        uL = uvn[:-1, 1:-1]
        vpad = np.empty((self.nx + 2, self.ny + 1))
        vpad[1:-1, :] = v
        vpad[0, :] = -v[0, :]
        vpad[-1, :] = -v[-1, :]
        v_c = vpad[1:-1, 1:-1]
        v_r = vpad[2:, 1:-1]
        v_l = vpad[:-2, 1:-1]
        uR_a = self._blend(uR, v_c, v_r)
        uL_a = self._blend(uL, v_l, v_c)
        div_v = ((uR * uR_a - uL * uL_a) + (vn * vn_a - vs * vs_a)) / h
        d2x_v = (vpad[2:, 1:-1] - 2.0 * v_c + vpad[:-2, 1:-1]) / h ** 2
        d2y_v = (v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]) / h ** 2
        v_new = v.copy()
        v_new[:, 1:-1] += dt * (-div_v + nu * (d2x_v + d2y_v))
        if self.body_force_y is not None:
            v_new[:, 1:-1] += dt * self.body_force_y[:, 1:-1]

        self.u, self.v = u_new, v_new
        self.apply_bcs()

    def project(self, dt: float, body_force_y=None) -> None:
        """Project the complete provisional velocity (no force double count)."""
        div = self.divergence()
        rhs = ((div - div.mean()) / dt).ravel()
        phi = self._poisson().solve(rhs).reshape(self.nx, self.ny)
        self.p += phi
        self.u[1:-1, :] -= dt * (phi[1:, :] - phi[:-1, :]) / self.h
        self.v[:, 1:-1] -= dt * (phi[:, 1:] - phi[:, :-1]) / self.h
        if getattr(self, "east_open", False):
            self.u[-1, :] -= self.u[-1, :].mean()
        self.apply_bcs()

    def step(self, dt: float) -> None:
        """One coupled step with all four isolated repairs active."""
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        self.body_force_y = self._buoyancy()
        self._momentum_step(dt)
        self.project(dt)
        self.step_temperature(dt)


def _line_extrema(uc: np.ndarray, vc: np.ndarray) -> dict:
    """Secondary de-Vahl-Davis-style diagnostics with explicit definitions."""
    ny, nx = uc.shape
    jmid = ny // 2
    imid = nx // 2
    # uc/vc are indexed [x, y].  The vertical midline is x=L/2 and the
    # horizontal midline is y=L/2.
    u_mid = uc[imid, :]
    v_mid = vc[:, jmid]
    return {
        "u_max_vertical_midline": float(np.max(np.abs(u_mid))),
        "u_max_vertical_midline_signed": float(u_mid[np.argmax(np.abs(u_mid))]),
        "v_max_horizontal_midline": float(np.max(np.abs(v_mid))),
        "v_max_horizontal_midline_signed": float(v_mid[np.argmax(np.abs(v_mid))]),
    }


def _streamfunction_on_vertical_midline(solver: CorrectedCavity) -> np.ndarray:
    """psi(y) at x=L/2 from psi(bottom)=0 and u=dpsi/dy."""
    uc, _ = solver.cell_velocity()
    h = solver.h
    imid = solver.nx // 2
    psi = np.zeros(solver.ny + 1)
    psi[1:] = np.cumsum(uc[imid, :]) * h
    return psi


def run_case(nx: int, ny: int, Ra: float, Pr: float = 0.71, *,
             t_final: float = 5.0, dt: float | None = None,
             kappa: float = 0.8, steady_window: int = 2000,
             steady_tol: float = 1.0e-5, max_steps: int | None = None,
             sample_every: int = 500) -> dict:
    """Run to a predeclared steady window and return JSON-safe diagnostics."""
    solver = CorrectedCavity(nx, ny, Ra, Pr, kappa=kappa)
    if dt is None:
        dt = _auto_dt(solver.h, Pr)
    t = 0.0
    step = 0
    nu_hist: list[float] = []
    residual_hist: list[float] = []
    t0 = time.time()
    max_steps = max_steps or int(np.ceil(t_final / dt))
    while step < max_steps and t < t_final - 0.5 * dt:
        solver.step(dt)
        t += dt
        step += 1
        nu_hist.append(solver.nusselt())
        residual_hist.append(solver.temperature_residual())
        if step % sample_every == 0 and len(nu_hist) >= steady_window:
            recent = np.asarray(nu_hist[-steady_window:])
            drift = float(np.ptp(recent) / max(abs(recent[-1]), 1.0e-12))
            if drift < steady_tol:
                break
    elapsed = time.time() - t0
    uc, vc = solver.cell_velocity()
    secondary = _line_extrema(uc, vc)
    psi_mid = _streamfunction_on_vertical_midline(solver)
    nu = solver.nusselt()
    ref = REFERENCE_NU.get(float(Ra))
    rec = {
        "nx": nx, "ny": ny, "Ra": float(Ra), "Pr": float(Pr),
        "dt": float(dt), "t_final": float(t), "steps": step,
        "elapsed_s": float(elapsed), "nu": float(nu),
        "nu_order1": float(solver.nusselt(order=1)),
        "ref_nu": ref,
        "rel_error": None if ref is None else float(abs(nu - ref) / abs(ref)),
        "steady": {
            "window_steps": steady_window,
            "tolerance": steady_tol,
            "last_window_nu_ptp": None if len(nu_hist) < steady_window else float(np.ptp(nu_hist[-steady_window:])),
            "last_temperature_residual": residual_hist[-1],
            "max_temperature_residual_last_window": float(np.max(residual_hist[-steady_window:])),
        },
        "secondary": {
            **secondary,
            "psi_midheight": float(psi_mid[-1]),
            "psi_max_abs_vertical_midline": float(np.max(np.abs(psi_mid))),
        },
        "max_divergence": solver.max_divergence(),
        "nu_history": nu_hist,
        "temperature_residual_history": residual_hist,
        "T": solver.T.tolist(), "u": solver.u.tolist(), "v": solver.v.tolist(),
    }
    return rec


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--Ra", type=float, default=1.0e4)
    p.add_argument("--Pr", type=float, default=0.71)
    p.add_argument("--nx", type=int, default=64)
    p.add_argument("--ny", type=int, default=None)
    p.add_argument("--t-final", type=float, default=5.0)
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--kappa", type=float, default=0.8)
    p.add_argument("--steady-tol", type=float, default=1.0e-5)
    p.add_argument("--out", type=Path, required=True)
    return p


def main() -> None:
    args = _parser().parse_args()
    rec = run_case(args.nx, args.ny or args.nx, args.Ra, args.Pr,
                   t_final=args.t_final, dt=args.dt, kappa=args.kappa,
                   steady_tol=args.steady_tol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: rec[k] for k in (
        "nx", "ny", "Ra", "Pr", "dt", "t_final", "steps", "elapsed_s",
        "nu", "nu_order1", "ref_nu", "rel_error", "steady", "secondary",
        "max_divergence")}, indent=2))


if __name__ == "__main__":
    main()
