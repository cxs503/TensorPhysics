"""Batched (vectorized) Hex8 shape functions for the fast SRI assembly.

The reference kernel evaluates the trilinear shape functions with a Python
loop over the 8 nodes for *each* Gauss point.  Here the same analytic
expressions are evaluated for all Gauss points at once with numpy
broadcasting, which is what makes the fast assembly ~30x quicker.

The expressions are identical to
:func:`tensorphysics.solid_fem.shape.hex8_shape`; see
:func:`verify_against_reference` in :mod:`fast_assembly` for the numerical
cross-check.
"""
from __future__ import annotations

import numpy as np

__all__ = ["HEX8_NATURAL", "GAUSS_2X2X2", "GAUSS_1PT", "hex8_shape_batch", "inv3_batch"]

#: Natural coordinates of the eight Hex8 nodes (same ordering as the
#: reference kernel).
HEX8_NATURAL = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=float,
)


def _gauss_1d_2() -> tuple[np.ndarray, np.ndarray]:
    g = 1.0 / np.sqrt(3.0)
    return np.array([-g, g]), np.array([1.0, 1.0])


def _tensor_rule(p: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    wts = []
    for i in range(len(p)):
        for j in range(len(p)):
            for k in range(len(p)):
                pts.append([p[i], p[j], p[k]])
                wts.append(w[i] * w[j] * w[k])
    return np.array(pts), np.array(wts)


#: 2x2x2 Gauss rule (full integration for Hex8).
GAUSS_2X2X2 = _tensor_rule(*_gauss_1d_2())
#: 1-point reduced rule (volumetric part of SRI for Hex8).
GAUSS_1PT = (np.array([[0.0, 0.0, 0.0]]), np.array([8.0]))


def hex8_shape_batch(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trilinear Hex8 shape functions at many Gauss points at once.

    Parameters
    ----------
    pts : (ngp, 3) array of natural coordinates ``(xi, eta, zeta)``.

    Returns
    -------
    N : (ngp, 8) shape-function values.
    dN : (ngp, 3, 8) derivatives; rows are d/dxi, d/deta, d/dzeta.
    """
    pts = np.asarray(pts, dtype=float)
    sa = HEX8_NATURAL  # (8, 3)
    fx = 1.0 + pts[:, 0:1] * sa[None, :, 0]  # (ngp, 8)
    fy = 1.0 + pts[:, 1:2] * sa[None, :, 1]
    fz = 1.0 + pts[:, 2:3] * sa[None, :, 2]
    N = 0.125 * fx * fy * fz
    dN = np.empty((pts.shape[0], 3, 8))
    dN[:, 0, :] = 0.125 * sa[None, :, 0] * fy * fz
    dN[:, 1, :] = 0.125 * sa[None, :, 1] * fx * fz
    dN[:, 2, :] = 0.125 * sa[None, :, 2] * fx * fy
    return N, dN


def inv3_batch(J: np.ndarray) -> np.ndarray:
    """Analytic inverse of a batch of 3x3 matrices.

    ``J`` has shape ``(..., 3, 3)``.  Uses the adjugate formula so the whole
    batch is inverted with plain vectorised arithmetic (numpy's
    ``linalg.inv`` on stacked 3x3 matrices is ~100x slower).
    """
    J = np.asarray(J, dtype=float)
    a = J[..., 0, 0]; b = J[..., 0, 1]; c = J[..., 0, 2]
    d = J[..., 1, 0]; e = J[..., 1, 1]; f = J[..., 1, 2]
    g = J[..., 2, 0]; h = J[..., 2, 1]; i = J[..., 2, 2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    inv = np.empty_like(J)
    inv[..., 0, 0] = e * i - f * h
    inv[..., 0, 1] = c * h - b * i
    inv[..., 0, 2] = b * f - c * e
    inv[..., 1, 0] = f * g - d * i
    inv[..., 1, 1] = a * i - c * g
    inv[..., 1, 2] = c * d - a * f
    inv[..., 2, 0] = d * h - e * g
    inv[..., 2, 1] = b * g - a * h
    inv[..., 2, 2] = a * e - b * d
    inv /= det[..., None, None]
    return inv
