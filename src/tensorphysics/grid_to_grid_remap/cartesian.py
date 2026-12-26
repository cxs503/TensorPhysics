"""Area-conservative exchange on a rectilinear hierarchy of aligned 2-D patches.

The last two axes are (y, x). Leading axes are independent components or
batches. Fields are real FP32/FP64 cell averages without ghost layers.
Densities on partially occupied cells include their occupied-area fraction.
For compressible flow transfer density and momentum, then recover velocity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch


def _field(a, shape, name, like=None):
    if not isinstance(a, torch.Tensor) or a.layout != torch.strided:
        raise TypeError(f"{name} must be a dense tensor")
    if a.dtype not in (torch.float32, torch.float64) or a.shape[-2:] != shape:
        raise ValueError(f"{name} requires FP32/FP64 and trailing shape {shape}")
    if like is not None and (a.shape[:-2] != like.shape[:-2] or
                             a.dtype != like.dtype or a.device != like.device):
        raise ValueError(f"{name} has different components, dtype or device")


def _area(area):
    if isinstance(area, bool) or not math.isfinite(area) or area <= 0:
        raise ValueError("cell_area must be finite and positive")
    return area


@dataclass(frozen=True)
class NestedPatch2D:
    """One rectangular child patch in parent-cell coordinates.

    shape is (ny, nx), box is half-open (x0, x1, y0, y1). A uniform parent
    cell covers ratio**2 children. For deeper refinement compose from the
    finest level back to the coarsest. Fields retain dtype, device and AD.
    """

    shape: tuple[int, int]
    box: tuple[int, int, int, int]
    ratio: int = 2

    def __post_init__(self):
        if not isinstance(self.shape, tuple) or not isinstance(self.box, tuple):
            raise TypeError("shape and box must be tuples")
        ny, nx = self.shape
        x0, x1, y0, y1 = self.box
        if any(type(i) is not int for i in (*self.shape, *self.box, self.ratio)):
            raise TypeError("integer indices and refinement ratio required")
        if self.ratio < 2 or not (0 <= x0 < x1 <= nx and 0 <= y0 < y1 <= ny):
            raise ValueError("invalid refinement ratio or patch extent")

    @property
    def fine_shape(self):
        x0, x1, y0, y1 = self.box
        return (y1 - y0) * self.ratio, (x1 - x0) * self.ratio

    @property
    def slices(self):
        x0, x1, y0, y1 = self.box
        return slice(y0, y1), slice(x0, x1)

    def restrict(self, fine: torch.Tensor) -> torch.Tensor:
        """Return area averages on the patch alone, in coarse resolution."""
        _field(fine, self.fine_shape, "fine")
        h, w = self.fine_shape
        r = self.ratio
        children = fine.reshape(*fine.shape[:-2], h // r, r, w // r, r)
        return children.mean(dim=(-3, -1))

    def inject(self, coarse: torch.Tensor) -> torch.Tensor:
        """Piecewise constant prolongation, the area-weighted adjoint of restriction."""
        _field(coarse, self.shape, "coarse")
        y, x = self.slices
        patch = coarse[..., y, x]
        return patch.repeat_interleave(self.ratio, -2).repeat_interleave(self.ratio, -1)

    def composite(self, coarse: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
        """Replace covered averages without adding overlapping contributions."""
        _field(coarse, self.shape, "coarse")
        _field(fine, self.fine_shape, "fine", coarse)
        y, x = self.slices
        result = coarse.clone()
        result[..., y, x] = self.restrict(fine)
        return result

    def integral(self, coarse: torch.Tensor, fine: torch.Tensor, *, cell_area=1.0):
        """Integrate active cells directly, independent of the remapped result."""
        _field(coarse, self.shape, "coarse")
        _field(fine, self.fine_shape, "fine", coarse)
        x0, x1, y0, y1 = self.box
        # Exclude covered parent values entirely, including stale NaN placeholders.
        outside = (coarse[..., :y0, :], coarse[..., y1:, :],
                   coarse[..., y0:y1, :x0], coarse[..., y0:y1, x1:])
        total = fine.sum(dim=(-2, -1), dtype=torch.float64) / self.ratio**2
        for strip in outside:
            total = total + strip.sum(dim=(-2, -1), dtype=torch.float64)
        return total * _area(cell_area)

    def reflux(self, coarse: torch.Tensor, parent_flux: Mapping[str, torch.Tensor],
               child_flux: Mapping[str, torch.Tensor], *, cell_area=1.0) -> torch.Tensor:
        """Correct exterior parent cells for mismatched face flux integrals.

        Both inputs are *outward from the patch*. Parent arrays (..., faces)
        span a full parent step. Child arrays (..., substeps, ratio * faces)
        contain signed integrals over each substep and subface. Order faces by
        increasing tangential coordinate. Synchronize the two time windows
        before calling. Each exterior cell receives the child total minus the
        corresponding parent transfer. The patch interior remains untouched.
        """
        _field(coarse, self.shape, "coarse")
        area = _area(cell_area)
        ny, nx = self.shape
        x0, x1, y0, y1 = self.box
        if x0 == 0 or y0 == 0 or x1 == nx or y1 == ny:
            raise ValueError("reflux needs one exterior parent cell on every side")
        h, w = y1 - y0, x1 - x0
        y, x = self.slices
        edges = {"west": (y, x0 - 1, h), "east": (y, x1, h),
                 "south": (y0 - 1, x, w), "north": (y1, x, w)}
        if set(parent_flux) != set(edges) or set(child_flux) != set(edges):
            raise ValueError("both levels must supply all four faces")
        result = coarse.clone()
        steps = None
        for side, (iy, ix, length) in edges.items():
            p, f = parent_flux[side], child_flux[side]
            for value in (p, f):
                if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                        or value.dtype != coarse.dtype or value.device != coarse.device):
                    raise ValueError(f"invalid {side} flux tensor")
            if (p.shape != (*coarse.shape[:-2], length) or f.ndim != coarse.ndim
                    or f.shape[:-2] != coarse.shape[:-2] or f.shape[-1] != length * self.ratio
                    or f.shape[-2] < 1 or steps not in (None, f.shape[-2])):
                raise ValueError(f"inconsistent {side} substeps or face layout")
            steps = f.shape[-2]
            total = f.reshape(*f.shape[:-2], steps, length, self.ratio).sum(dim=(-3, -1))
            corrected = coarse[..., iy, ix] + (total - p) / area
            if not torch.isfinite(corrected).all():
                raise FloatingPointError(f"nonfinite reflux at {side} interface")
            result[..., iy, ix] = corrected
        return result
