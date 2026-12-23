"""Structural vibration velocity spectrum V(f).

Provides synthetic vibration velocity spectra for cabin noise propagation
analysis. The velocity spectrum can be:

1. **Synthetic** — a prescribed power-law spectrum with modal peaks,
   representing a typical machinery-induced vibration environment.
2. **From external module** — a wrapper that accepts a velocity spectrum
   array from an external vibration solver (e.g., TensorFEM structural
   response).

The spectrum is defined as a one-sided power spectral density (PSD) of
velocity, ``S_v(f)`` in ``(m/s)^2/Hz``, from which the RMS velocity in
each 1/3-octave band is computed.

Reference: ISO 6954:2000 — Ships and marine technology — Evaluation of
human exposure to whole-body vibration in ship compartments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .bands import OneThirdOctaveBands, band_mean_square, one_third_octave_bands

__all__ = [
    "VibrationSpectrum",
    "synthetic_machinery_spectrum",
    "rms_velocity_from_spectrum",
    "velocity_spectrum_to_bands",
]


@dataclass(frozen=True)
class VibrationSpectrum:
    """A discrete one-sided velocity PSD ``S_v(f)``.

    Attributes
    ----------
    frequency_hz : np.ndarray
        Frequency axis (Hz), ascending.
    velocity_psd : np.ndarray
        One-sided PSD of velocity, ``(m/s)^2/Hz``, same shape as ``frequency_hz``.
    """

    frequency_hz: np.ndarray
    velocity_psd: np.ndarray

    def __post_init__(self) -> None:
        if self.frequency_hz.ndim != 1:
            raise ValueError("frequency_hz must be 1-D")
        if self.velocity_psd.shape != self.frequency_hz.shape:
            raise ValueError("velocity_psd must have the same shape as frequency_hz")
        if not np.all(np.diff(self.frequency_hz) > 0):
            raise ValueError("frequency_hz must be strictly ascending")
        if np.any(self.velocity_psd < 0):
            raise ValueError("PSD must be non-negative")

    @property
    def n_points(self) -> int:
        return len(self.frequency_hz)

    @property
    def f_min(self) -> float:
        return float(self.frequency_hz[0])

    @property
    def f_max(self) -> float:
        return float(self.frequency_hz[-1])

    def as_dict(self) -> Dict[str, Any]:
        return {
            "f_min_hz": self.f_min,
            "f_max_hz": self.f_max,
            "n_points": self.n_points,
            "frequency_hz": self.frequency_hz.tolist(),
            "velocity_psd": self.velocity_psd.tolist(),
        }


def synthetic_machinery_spectrum(
    f_min_hz: float = 10.0,
    f_max_hz: float = 8000.0,
    n_points: int = 4096,
    base_level_db: float = -60.0,
    modal_peaks: Optional[List[Tuple[float, float, float]]] = None,
    damping_ratio: float = 0.02,
) -> VibrationSpectrum:
    """Synthetic machinery-induced vibration velocity spectrum.

    Parameters
    ----------
    f_min_hz, f_max_hz : float
        Frequency range (Hz).
    n_points : int
        Number of spectral lines.
    base_level_db : float
        Base PSD level in dB re (m/s)^2/Hz.
    modal_peaks : list of (f_centre, amplitude_db, Q), optional
        Additional modal peaks superimposed on the base spectrum.
        Each tuple: centre frequency (Hz), amplitude relative to base (dB),
        quality factor Q.
    damping_ratio : float
        Structural damping ratio (used for modal peak width).

    Returns
    -------
    VibrationSpectrum
        The synthetic velocity PSD.
    """
    f = np.logspace(math.log10(f_min_hz), math.log10(f_max_hz), n_points)
    omega = 2.0 * np.pi * f

    # Base spectrum: power-law decay ``S_v ~ f^(-2)`` (typical for machinery)
    base_psd = 10.0 ** (base_level_db / 10.0) * (100.0 / f) ** 2.0

    # Add modal peaks
    if modal_peaks is None:
        modal_peaks = [
            (50.0, 10.0, 20.0),   # Engine order 1x at 50 Hz
            (100.0, 8.0, 30.0),   # Engine order 2x at 100 Hz
            (200.0, 6.0, 40.0),   # Gear mesh at 200 Hz
            (400.0, 4.0, 50.0),   # Blade pass at 400 Hz
        ]

    modal_contribution = np.zeros_like(f)
    for f_c, amp_db, Q in modal_peaks:
        omega_c = 2.0 * np.pi * f_c
        # Lorentzian peak: ``A / (1 + Q^2 * ((omega/omega_c) - (omega_c/omega))^2)``
        ratio = omega / omega_c
        peak = (10.0 ** (amp_db / 10.0) * base_psd[0]) / (
            1.0 + Q ** 2 * (ratio - 1.0 / ratio) ** 2
        )
        modal_contribution += peak

    psd = base_psd + modal_contribution

    return VibrationSpectrum(frequency_hz=f, velocity_psd=psd)


def rms_velocity_from_spectrum(spec: VibrationSpectrum) -> float:
    """RMS velocity from the velocity PSD (integral over all frequencies).

    ``v_rms = sqrt(int S_v(f) df)``.
    """
    f = spec.frequency_hz
    psd = spec.velocity_psd
    # Trapezoidal integration
    v_rms_sq = float(np.trapezoid(psd, f))
    return math.sqrt(max(v_rms_sq, 0.0))


def velocity_spectrum_to_bands(
    spec: VibrationSpectrum,
    bands: Optional[OneThirdOctaveBands] = None,
) -> np.ndarray:
    """Velocity PSD integrated into 1/3-octave bands.

    Returns the mean-square velocity in each band, ``(m/s)^2``.
    """
    if bands is None:
        bands = one_third_octave_bands(spec.f_min, spec.f_max)
    return band_mean_square(spec.frequency_hz, spec.velocity_psd, bands)


def velocity_rms_from_bands(
    spec: VibrationSpectrum,
    bands: Optional[OneThirdOctaveBands] = None,
) -> np.ndarray:
    """RMS velocity in each 1/3-octave band.

    Returns ``sqrt(mean_square)`` for each band.
    """
    ms = velocity_spectrum_to_bands(spec, bands)
    return np.sqrt(np.maximum(ms, 0.0))


def velocity_db_from_bands(
    spec: VibrationSpectrum,
    bands: Optional[OneThirdOctaveBands] = None,
    reference: float = 1e-9,  # m/s (ISO 6954 reference)
) -> np.ndarray:
    """Velocity level in dB re reference in each 1/3-octave band.

    ``L_v = 20 log10(v_rms / v_ref)``.
    """
    v_rms = velocity_rms_from_bands(spec, bands)
    return 20.0 * np.log10(np.maximum(v_rms, 1e-30) / reference)
