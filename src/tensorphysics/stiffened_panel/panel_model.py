"""Stiffened web-panel model: one sub-panel between two T-stiffeners.

The web sub-panel (span ``a``, breadth ``b``, thickness ``t``) is modelled
with the verified :class:`~tensorphysics.plate_buckling.PlateModel` (Q4
membrane + bicubic Hermite bending, von Karman geometric nonlinearity,
layered bilinear von Mises plasticity).  The two adjacent T-stiffeners are
idealised as simply-supported edges (the classical stiffened-panel
idealisation), so the sub-panel boundary condition is ``SSSS``.

The ice patch load is idealised as a **uniform uniaxial compressive stress**
on the loaded edges (the patch force distributed over the sub-panel area, see
:func:`~tensorphysics.stiffened_panel.ice_patch_adapter.equivalent_compression`);
this is the first-order calibration surface.  Initial geometric imperfection
is applied as a single-mode out-of-plane deflection (the first buckling mode
shape, amplitude ``L/1000`` or ``L/200`` where ``L`` is the sub-panel span).

The ultimate load is the peak of the arc-length (Riks) load-deflection path,
reported both as a stress (``sigma_u``) and as a force per unit span length
(``Q_u = sigma_u * t * b``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..plate_buckling import PlateGeometry, PlateModel
from .geometry import StiffenedPanelGeometry
from .ice_patch_adapter import IcePatchSpec, equivalent_compression

__all__ = ["StiffenedPanelModel", "PanelResult"]


@dataclass
class PanelResult:
    """Result of a stiffened web-panel ultimate-strength analysis."""

    sigma_u: float          # ultimate compressive stress (Pa)
    Q_u: float              # ultimate force per unit span length (N/m)
    lam_u: float            # load factor at the peak
    n_steps: int
    path: list = field(default_factory=list)
    failure_mode: str = ""
    plastic_fraction: float = 0.0
    w_max: float = 0.0
    sigma_cr: float = 0.0   # linear (elastic) critical stress (Pa)


class StiffenedPanelModel:
    """Nonlinear FE model of one web sub-panel of a stiffened panel.

    Parameters
    ----------
    geom:
        :class:`~tensorphysics.stiffened_panel.geometry.StiffenedPanelGeometry`.
    nx, ny:
        Mesh resolution of the web sub-panel (elements along x and y).
    n_layers:
        Through-thickness integration layers.
    """

    def __init__(self, geom: StiffenedPanelGeometry, nx: int, ny: int,
                 n_layers: int = 5):
        self.geom = geom
        self.web_geom = PlateGeometry(
            a=geom.a, b=geom.b, t=geom.t, E=geom.E, nu=geom.nu,
            sigma_y=geom.sigma_y, E_t=geom.E_t, nx=nx, ny=ny)
        self.model = PlateModel(self.web_geom, bc="SSSS", n_layers=n_layers)

    # ------------------------------------------------------------- imperfection
    def apply_imperfection(self, amplitude: float,
                           mode: Optional[np.ndarray] = None) -> None:
        """Apply a single-mode initial out-of-plane imperfection.

        ``amplitude`` is the peak deflection (m).  If ``mode`` is None the
        first linear-buckling mode shape is used (normalised to unit peak).
        """
        if mode is None:
            buck = self.model.linear_buckling(sigma_ref=1.0)
            w_mode = buck.mode[6 * np.arange(self.web_geom.n_nodes) + 2]
            peak = float(np.max(np.abs(w_mode)))
            if peak <= 0:
                raise RuntimeError("buckling mode has zero out-of-plane content")
            mode = w_mode / peak
        else:
            peak = float(np.max(np.abs(mode)))
            mode = mode / peak
        nid = np.arange(self.web_geom.n_nodes)
        self.model.u[6 * nid + 2] = amplitude * mode
        # store as the stress-free reference geometry
        self.model._d0_b = self.model.u[self.model.edof_bend].copy()

    # ------------------------------------------------------------------ loads
    def compression_load(self, sigma_ref: float = 1.0) -> np.ndarray:
        """Uniaxial compressive edge load (reference stress ``sigma_ref``)."""
        return self.model.compression_load(sigma_ref)

    def linear_buckling(self) -> Dict[str, float]:
        """Linearised buckling: returns sigma_cr and the mode shape."""
        buck = self.model.linear_buckling(sigma_ref=1.0)
        w_mode = buck.mode[6 * np.arange(self.web_geom.n_nodes) + 2]
        return {"sigma_cr": float(buck.sigma_cr), "mode": w_mode}

    # ------------------------------------------------------------------ solve
    def solve_ultimate(self, sigma_patch: float, amplitude: float,
                       max_steps: int = 200, max_iter: int = 25,
                       tol_force: float = 1e-7) -> PanelResult:
        """Arc-length continuation to the post-ultimate branch.

        Parameters
        ----------
        sigma_patch:
            The compressive stress induced by the ice patch (Pa).  This is the
            *reference* stress; the load factor ``lam`` scales it, so the
            physical stress is ``lam * sigma_patch``.
        amplitude:
            Imperfection amplitude (m).
        """
        # linear buckling first (for the imperfection mode + sigma_cr)
        lin = self.linear_buckling()
        self.model.reset_state(keep_imperfection=False)
        self.apply_imperfection(amplitude, mode=lin["mode"])
        # reference load = yield stress so the load factor at yield is 1 and
        # the peak (below yield for a slender plate) is found in few steps
        sy = self.geom.sigma_y
        F_var = self.compression_load(sigma_ref=sy)
        res = self.model.solve_arc_length(
            F_var, F_const=None, max_steps=max_steps, max_iter=max_iter,
            tol_force=tol_force, sigma_ref=sy, ds0=6e-4)
        sigma_u = float(res["sigma_ultimate"])
        b, t = self.geom.b, self.geom.t
        Q_u = sigma_u * t * b          # N per unit span length
        # plastic fraction at the end of the path
        sig = self.model._sigma_gp
        mean = (sig[..., 0] + sig[..., 1]) / 3.0
        q = np.sqrt(np.maximum(1.5 * (
            (sig[..., 0] - mean) ** 2 + (sig[..., 1] - mean) ** 2 + mean**2
            + 2.0 * sig[..., 2] ** 2), 0.0))
        frac = float(np.mean(q >= self.geom.sigma_y))
        w_max = float(np.max(np.abs(
            self.model.u[6 * np.arange(self.web_geom.n_nodes) + 2])))
        return PanelResult(
            sigma_u=sigma_u, Q_u=Q_u,
            lam_u=float(res["lam_ultimate"]), n_steps=int(res["n_steps"]),
            path=res["path"], plastic_fraction=frac, w_max=w_max,
            sigma_cr=float(lin["sigma_cr"]))
