"""Stiffened panel geometry: one frame span with three T-stiffeners.

The panel is a rectangular web plate of span ``a`` (frame spacing, x) and
total height ``B`` (y) that is divided by ``n_stiff`` T-stiffeners into
``n_stiff + 1`` identical web sub-panels, each of breadth ``b = B /
(n_stiff + 1)``.  The web sub-panel is the finite-element calibration unit:
the stiffeners act as simply-supported edges (the classical idealisation of a
stiffened plate panel), while the stiffener sections themselves are characterised
by their area, second moment of area and flange local-buckling breadth so that
the three failure modes named in the task (web-panel buckling / flange local
buckling / overall panel buckling) can each be checked.

Conventions match :mod:`tensorphysics.plate_buckling`: x is the loaded
(longitudinal) direction, y the transverse (breadth) direction, compression is
negative in the uniaxial edge load but reported as a positive magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class TStiffener:
    """T-section stiffener (web + flange), all dimensions in metres.

    Parameters
    ----------
    h_web, t_web:
        Stiffener web height and thickness.
    b_flange, t_flange:
        Flange width (total, both sides) and thickness.
    """

    h_web: float
    t_web: float
    b_flange: float
    t_flange: float

    @property
    def area(self) -> float:
        """Total cross-section area (web + flange), m^2."""
        return self.h_web * self.t_web + self.b_flange * self.t_flange

    @property
    def i_web(self) -> float:
        """Second moment of area of the stiffener web about its own centroid,
        m^4 (the axis that resists the web-panel bending, i.e. the axis
        parallel to the plate mid-surface)."""
        return self.t_web * self.h_web**3 / 12.0

    @property
    def i_flange(self) -> float:
        """Second moment of area of the flange about the section centroid, m^4.

        Parallel-axis: the flange centroid sits at ``h_web/2`` from the
        section centroid (the web centroid), so
        ``I = b t^3/12 + (b t) (h_web/2)^2``.
        """
        return (self.b_flange * self.t_flange**3 / 12.0
                + self.b_flange * self.t_flange * (self.h_web / 2.0) ** 2)

    @property
    def i_total(self) -> float:
        """Second moment of area of the full T-section about the section
        centroid, m^4 (web + flange, parallel-axis combined)."""
        # Combined centroid: take the web base (plate mid-surface) as origin.
        # Web centroid at h_web/2, flange centroid at h_web.
        a_w = self.h_web * self.t_web
        a_f = self.b_flange * self.t_flange
        y_bar = (a_w * (self.h_web / 2.0) + a_f * self.h_web) / (a_w + a_f)
        i_w = self.t_web * self.h_web**3 / 12.0 + a_w * (self.h_web / 2.0 - y_bar) ** 2
        i_f = (self.b_flange * self.t_flange**3 / 12.0
               + a_f * (self.h_web - y_bar) ** 2)
        return i_w + i_f

    @property
    def flange_breadth(self) -> float:
        """Outstand flange breadth (one side), m -- the local-buckling width
        of the flange plate."""
        return 0.5 * self.b_flange

    @property
    def flange_slenderness(self) -> float:
        """Flange outstand slenderness ``d/t`` (d = outstand breadth)."""
        return self.flange_breadth / self.t_flange


@dataclass(frozen=True)
class StiffenedPanelGeometry:
    """One frame span of a stiffened web panel.

    Parameters
    ----------
    a:
        Frame spacing (span, x), m.
    B:
        Total web height (y), m.
    t:
        Web plate thickness, m.
    n_stiff:
        Number of T-stiffeners (the task fixes this to 3).
    E, nu, sigma_y, E_t:
        Web plate material (bilinear von Mises; ``E_t = 0`` is
        elastic-perfectly-plastic).
    stiffener:
        The T-stiffener section.
    """

    a: float
    B: float
    t: float
    n_stiff: int = 3
    E: float = 2.10e11
    nu: float = 0.3
    sigma_y: float = 3.55e8
    E_t: float = 0.0
    stiffener: TStiffener = TStiffener(
        h_web=0.100, t_web=0.008, b_flange=0.100, t_flange=0.008)

    # ------------------------------------------------------------------ props
    @property
    def n_subpanels(self) -> int:
        return self.n_stiff + 1

    @property
    def b(self) -> float:
        """Web sub-panel breadth (stiffener spacing), m."""
        return self.B / self.n_subpanels

    @property
    def aspect(self) -> float:
        """Sub-panel aspect ratio ``a/b``."""
        return self.a / self.b

    @property
    def beta(self) -> float:
        """Sub-panel slenderness ``beta = (b/t) sqrt(sigma_y/E)``."""
        return (self.b / self.t) * np.sqrt(self.sigma_y / self.E)

    @property
    def flexural_rigidity(self) -> float:
        """Web plate flexural rigidity ``D = E t^3 / (12 (1-nu^2))``, N m."""
        return self.E * self.t**3 / (12.0 * (1.0 - self.nu**2))

    @property
    def plate_area(self) -> float:
        """Web sub-panel area, m^2."""
        return self.a * self.b

    def as_dict(self) -> Dict[str, float]:
        return {
            "a": self.a, "B": self.B, "t": self.t,
            "n_stiff": self.n_stiff, "b": self.b,
            "aspect": self.aspect, "beta": self.beta,
            "D": self.flexural_rigidity,
            "E": self.E, "nu": self.nu, "sigma_y": self.sigma_y,
            "stiffener_area": self.stiffener.area,
            "stiffener_i_total": self.stiffener.i_total,
            "flange_breadth": self.stiffener.flange_breadth,
            "flange_slenderness": self.stiffener.flange_slenderness,
        }
