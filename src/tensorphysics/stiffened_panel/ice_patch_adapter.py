"""Adapter layer: upstream ice-load field -> web-panel patch load.

Upstream node P34153W3-N01 (in flight, m34403) delivers a spatially
correlated ice pressure field reconstructed by Kriging.  This module is the
**only** place that consumes that upstream product; if the upstream interface
drifts, only this file changes.

Assumed interface contract (declared in the mission report field
``interface_contract``):

* payload: JSON object (or dict) with keys
  - ``p_nominal`` (float, Pa): nominal design ice pressure over the patch
    (peak of the POLARIS spectrum, thickness-scaled);
  - ``patch_length`` (float, m): patch extent along the frame spacing (x);
  - ``patch_width`` (float, m): patch extent across the stiffeners (y);
  - ``patch_center`` (list[float, float], m): patch centre in panel
    coordinates (x from the left frame, y from the web toe);
  - optional ``pressure_field`` (dict): ``{"x": [...], "y": [...],
    "p": [[...]]}`` grid of the Kriging reconstruction (Pa); when present the
    patch pressure is the area average of the field over the patch rectangle.
* units: strict SI (Pa, m).
* the patch is a rectangle; no rotation.

The adapter clips the patch to the web sub-panel and returns an
:class:`IcePatchSpec` consumed by the panel model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class IcePatchSpec:
    """Ice patch clipped to one web sub-panel.

    Attributes
    ----------
    x0, x1, y0, y1:
        Patch rectangle in panel coordinates (m), clipped to ``[0, a] x
        [0, b]``.
    p:
        Uniform patch pressure (Pa).
    l_ratio:
        Patch length ratio ``l/a`` (unclipped, as specified).
    """

    x0: float
    x1: float
    y0: float
    y1: float
    p: float
    l_ratio: float

    @property
    def length(self) -> float:
        return self.x1 - self.x0

    @property
    def width(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.length * self.width

    def as_dict(self) -> Dict[str, float]:
        return {
            "x0": self.x0, "x1": self.x1, "y0": self.y0, "y1": self.y1,
            "p": self.p, "l_ratio": self.l_ratio,
            "length": self.length, "width": self.width, "area": self.area,
        }


def _clip(x0: float, x1: float, lo: float, hi: float) -> Tuple[float, float]:
    return max(x0, lo), min(x1, hi)


def patch_from_upstream(payload: Dict, a: float, b: float) -> IcePatchSpec:
    """Convert an upstream ice-load payload to a clipped patch spec.

    Parameters
    ----------
    payload:
        Upstream dict (see module docstring for the contract).
    a, b:
        Web sub-panel span and breadth (m).
    """
    p_nominal = float(payload["p_nominal"])
    l = float(payload["patch_length"])
    w = float(payload["patch_width"])
    cx, cy = (float(v) for v in payload["patch_center"])

    # Optional Kriging field: area-average the pressure over the patch.
    p = p_nominal
    field = payload.get("pressure_field")
    if field is not None:
        xs = np.asarray(field["x"], dtype=float)
        ys = np.asarray(field["y"], dtype=float)
        P = np.asarray(field["p"], dtype=float)
        # cell centres and extents of the (uniform) grid
        dx = np.empty_like(xs)
        dy = np.empty_like(ys)
        dx[1:-1] = 0.5 * (xs[2:] - xs[:-2])
        dx[0] = 0.5 * (xs[1] - xs[0])
        dx[-1] = 0.5 * (xs[-1] - xs[-2])
        dy[1:-1] = 0.5 * (ys[2:] - ys[:-2])
        dy[0] = 0.5 * (ys[1] - ys[0])
        dy[-1] = 0.5 * (ys[-1] - ys[-2])
        xc = xs
        yc = ys
        inx = (xc >= cx - 0.5 * l) & (xc <= cx + 0.5 * l)
        iny = (yc >= cy - 0.5 * w) & (yc <= cy + 0.5 * w)
        sel = np.outer(inx, iny).T  # shape (len(ys), len(xs)) to match P
        if sel.any():
            wts = np.outer(dy, dx)[sel]
            p = float((P[sel] * wts).sum() / wts.sum())

    x0, x1 = _clip(cx - 0.5 * l, cx + 0.5 * l, 0.0, a)
    y0, y1 = _clip(cy - 0.5 * w, cy + 0.5 * w, 0.0, b)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("patch does not intersect the web sub-panel")
    return IcePatchSpec(x0=x0, x1=x1, y0=y0, y1=y1, p=p,
                        l_ratio=l / a)


def equivalent_compression(patch: IcePatchSpec, a: float, b: float) -> float:
    """Patch load converted to a uniform web-panel compressive stress (Pa).

    The patch force ``Q = p * A_patch`` is distributed over the sub-panel
    area ``a*b``:  ``sigma = Q / (a b)``.  This is the first-order
    idealisation used to drive the uniaxial-compression calibration surface;
    the local patch pressure is applied on top of it by the panel model.
    """
    return patch.p * patch.area / (a * b)
