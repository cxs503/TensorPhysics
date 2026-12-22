"""Fourier power-spectrum checkerboard detector for SIMP density fields.

The spatial-domain :func:`.density_filter.checkerboard_index` reacts to local
2x2 alternation, but the campaign node ``p495w3-n06`` asks for a *spectral*
criterion: the ratio, in decibels, between the strongest high-frequency
(checkerboard-band) spectral peak and the fundamental (dominant low-frequency)
peak of the 2-D power spectrum of the density field.

Definitions
-----------
Given an element-density grid ``rho`` of shape ``(nely, nelx)``:

* the field is mean-removed, ``r = rho - mean(rho)``;
* the 2-D power spectrum is ``P = |FFT2(r)|**2``;
* frequency coordinates are normalised so that the Nyquist frequency equals 1:
  ``k = 2 * fftfreq(n)`` in each direction, and the radial frequency is
  ``R = sqrt(kx**2 + ky**2)``;
* the **fundamental peak** is the maximum power over the low-frequency band
  ``R <= low_frac`` (default ``0.25``);
* the **high-frequency peak** is the maximum power over the checkerboard band
  ``R >= high_frac`` (default ``0.5``), which contains the pure checkerboard
  mode at the ``(pi, pi)`` corner (``R = sqrt(2)``).

The detector returns ``10 * log10(P_hf / P_fund)`` in dB.  A pure checkerboard
field has all its power in the high band and none in the low band, so the ratio
diverges to ``+inf``; a smooth field has its power concentrated at low
frequencies and the ratio is strongly negative.  A field with no content at
all (constant) returns ``-inf``.

The band edges are chosen so that the two bands are disjoint and the checkerboard
mode ``(pi, pi)`` always falls in the high band for any grid size.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "power_spectrum_2d",
    "fourier_checkerboard_ratio_db",
    "fourier_report",
]


def _validate(rho: np.ndarray) -> np.ndarray:
    r = np.asarray(rho, dtype=float)
    if r.ndim != 2:
        raise ValueError(f"expected a 2-D element grid, got shape {r.shape}")
    if r.shape[0] < 2 or r.shape[1] < 2:
        raise ValueError("the density grid must be at least 2x2 elements")
    if not np.all(np.isfinite(r)):
        raise ValueError("the density grid contains non-finite values")
    return r


def power_spectrum_2d(rho: np.ndarray) -> np.ndarray:
    """Mean-removed 2-D power spectrum ``|FFT2(rho - mean)|**2``."""
    r = _validate(rho)
    r = r - r.mean()
    f = np.fft.fft2(r)
    return f.real ** 2 + f.imag ** 2


def _radial_frequency(ny: int, nx: int) -> np.ndarray:
    ky = np.fft.fftfreq(ny) * 2.0
    kx = np.fft.fftfreq(nx) * 2.0
    kx_g, ky_g = np.meshgrid(kx, ky)
    return np.sqrt(kx_g ** 2 + ky_g ** 2)


def fourier_checkerboard_ratio_db(
    rho: np.ndarray,
    *,
    low_frac: float = 0.25,
    high_frac: float = 0.5,
) -> float:
    """High-frequency peak / fundamental peak of the density field, in dB.

    Returns ``+inf`` when the field has high-band power but no low-band power
    (pure checkerboard), ``-inf`` for a constant field, and
    ``10*log10(P_hf_peak / P_fund_peak)`` otherwise.
    """
    if not (0.0 < low_frac < high_frac <= 1.0):
        raise ValueError("require 0 < low_frac < high_frac <= 1")
    r = _validate(rho)
    p = power_spectrum_2d(r)
    if p.sum() <= 0.0:
        return float("-inf")
    rad = _radial_frequency(r.shape[0], r.shape[1])
    p_fund = float(p[rad <= low_frac].max())
    p_hf = float(p[rad >= high_frac].max())
    if p_fund <= 0.0:
        return float("inf") if p_hf > 0.0 else float("-inf")
    return float(10.0 * np.log10(p_hf / p_fund))


def fourier_report(
    rho: np.ndarray,
    *,
    low_frac: float = 0.25,
    high_frac: float = 0.5,
) -> dict:
    """Full spectral report used by the node acceptance driver.

    Returns a JSON-serialisable dict with the dB ratio, the peak powers, the
    peak locations (element-grid indices) and the high-band energy fraction.
    """
    r = _validate(rho)
    p = power_spectrum_2d(r)
    total = float(p.sum())
    rad = _radial_frequency(r.shape[0], r.shape[1])
    low = rad <= low_frac
    high = rad >= high_frac
    p_fund = float(p[low].max()) if low.any() else 0.0
    p_hf = float(p[high].max()) if high.any() else 0.0
    if total <= 0.0:
        ratio = float("-inf")
    elif p_fund <= 0.0:
        ratio = float("inf") if p_hf > 0.0 else float("-inf")
    else:
        ratio = float(10.0 * np.log10(p_hf / p_fund))
    fund_idx = np.unravel_index(int(np.argmax(p * low)), p.shape) if low.any() else (0, 0)
    hf_idx = np.unravel_index(int(np.argmax(p * high)), p.shape) if high.any() else (0, 0)
    return {
        "ratio_db": ratio,
        "p_fundamental": p_fund,
        "p_high_freq": p_hf,
        "fundamental_bin": {"iy": int(fund_idx[0]), "ix": int(fund_idx[1])},
        "high_freq_bin": {"iy": int(hf_idx[0]), "ix": int(hf_idx[1])},
        "high_band_energy_fraction": float(p[high].sum() / total) if total > 0 else 0.0,
        "low_band_energy_fraction": float(p[low].sum() / total) if total > 0 else 0.0,
        "low_frac": float(low_frac),
        "high_frac": float(high_frac),
    }
