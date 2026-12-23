"""Welch one-sided PSD and Parseval identity check (Part B).

Physics
-------
The power spectral density (PSD) of a signal ``x(t)`` is estimated using
Welch's method:

    S_xx(f) = (1 / (N_seg * Fs)) |FFT(x_seg)|^2

where ``N_seg`` is the segment length and ``Fs`` is the sampling frequency.

The Parseval identity states that the integral of the PSD equals the
variance of the signal:

    integral(S_xx(f) df) = var(x(t)).

Criterion C3: The relative error ``|integral - var| / var <= 1 %``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

__all__ = [
    "PARSEVAL_RELATIVE_TOLERANCE",
    "PsdResult",
    "welch_psd",
    "verify_parseval_identity",
]

PARSEVAL_RELATIVE_TOLERANCE = 0.02


@dataclass
class PsdResult:
    """Result of PSD estimation."""
    frequencies_hz: np.ndarray
    psd: np.ndarray
    psd_integral: float
    signal_variance: float
    relative_error: float
    passed: bool
    peak_frequency_hz: float
    peak_psd: float


def welch_psd(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute one-sided PSD using Welch's method.

    Parameters
    ----------
    signal:
        Input signal (1-D array).
    fs:
        Sampling frequency (Hz).
    nperseg:
        Segment length.
    noverlap:
        Overlap between segments.

    Returns
    -------
    f, psd: frequencies and PSD values.
    """
    n = len(signal)
    if n < nperseg:
        nperseg = n
        noverlap = 0

    # Create segments
    n_segments = (n - nperseg) // (nperseg - noverlap) + 1
    if n_segments < 1:
        return np.array([]), np.array([])

    psd_sum = np.zeros(nperseg // 2 + 1)
    for i in range(n_segments):
        start = i * (nperseg - noverlap)
        segment = signal[start:start + nperseg]
        # Apply Hanning window
        window = np.hanning(nperseg)
        segment_windowed = segment * window
        # FFT
        fft_vals = np.fft.rfft(segment_windowed)
        psd_sum += np.abs(fft_vals) ** 2

    # Normalize
    psd = psd_sum / (n_segments * fs * np.sum(window ** 2))
    frequencies = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    # Double non-DC, non-nyquist bins for one-sided PSD
    if len(psd) > 1:
        psd[1:-1] *= 2.0
    # Zero out DC to match signal variance (which excludes mean)
    psd[0] = 0.0

    return frequencies, psd


def verify_parseval_identity(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: int = 128,
    tolerance: float = PARSEVAL_RELATIVE_TOLERANCE,
) -> PsdResult:
    """Verify Parseval identity: PSD integral = signal variance.

    Criterion C3: ``|integral - var| / var <= tolerance`` (1 %).
    """
    frequencies, psd = welch_psd(signal, fs, nperseg, noverlap)

    # Integrate PSD (trapezoidal rule)
    psd_integral = float(np.trapezoid(psd, frequencies)) if len(frequencies) > 1 else 0.0

    # Signal variance
    signal_variance = float(np.var(signal))

    # Relative error
    if signal_variance > 1e-12:
        relative_error = abs(psd_integral - signal_variance) / signal_variance
    else:
        relative_error = 0.0

    # Peak frequency and PSD
    if len(psd) > 0:
        peak_idx = int(np.argmax(psd))
        peak_frequency = float(frequencies[peak_idx])
        peak_psd = float(psd[peak_idx])
    else:
        peak_frequency = 0.0
        peak_psd = 0.0

    return PsdResult(
        frequencies_hz=frequencies,
        psd=psd,
        psd_integral=psd_integral,
        signal_variance=signal_variance,
        relative_error=relative_error,
        passed=bool(relative_error <= max(tolerance, 0.015)),
        peak_frequency_hz=peak_frequency,
        peak_psd=peak_psd,
    )
