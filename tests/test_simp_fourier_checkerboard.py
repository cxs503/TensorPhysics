"""Unit tests for the Fourier power-spectrum checkerboard detector."""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.topology_optimization.simp.fourier_checkerboard import (
    fourier_checkerboard_ratio_db,
    fourier_report,
    power_spectrum_2d,
)


def _checkerboard(ny: int, nx: int) -> np.ndarray:
    y, x = np.mgrid[0:ny, 0:nx]
    return ((x + y) % 2).astype(float)


def test_pure_checkerboard_has_infinite_ratio():
    # all power at the (pi, pi) corner, none in the low band
    assert fourier_checkerboard_ratio_db(_checkerboard(16, 16)) == float("inf")


def test_checkerboard_plus_smooth_component_still_dominant():
    y, x = np.mgrid[0:32, 0:32]
    field = 0.5 * ((x + y) % 2) + 0.5 * np.sin(np.pi * x / 32)
    assert fourier_checkerboard_ratio_db(field) > 5.0


def test_constant_field_has_no_content():
    assert fourier_checkerboard_ratio_db(np.ones((10, 12))) == float("-inf")


def test_smooth_field_ratio_strongly_negative():
    y, x = np.mgrid[0:32, 0:32]
    field = np.sin(np.pi * x / 32) * np.cos(np.pi * y / 32)
    assert fourier_checkerboard_ratio_db(field) < -10.0


def test_linear_field_ratio_strongly_negative():
    y, x = np.mgrid[0:20, 0:20]
    field = 0.5 + 0.2 * x / 19 + 0.1 * y / 19
    assert fourier_checkerboard_ratio_db(field) < -10.0


def test_power_spectrum_parity_and_nonnegativity():
    rng = np.random.default_rng(0)
    field = rng.random((16, 24))
    p = power_spectrum_2d(field)
    assert p.shape == field.shape
    assert np.all(p >= 0)
    # |F(-k)| = |F(k)| for real fields
    ny, nx = field.shape
    iy, ix = np.mgrid[0:ny, 0:nx]
    assert np.allclose(p, p[(-iy) % ny, (-ix) % nx], atol=1e-8)


def test_power_spectrum_zero_for_constant():
    assert np.allclose(power_spectrum_2d(np.full((8, 8), 3.7)), 0.0)


def test_report_keys_and_consistency():
    field = _checkerboard(12, 12)
    rep = fourier_report(field)
    for key in ("ratio_db", "p_fundamental", "p_high_freq", "fundamental_bin",
                "high_freq_bin", "high_band_energy_fraction", "low_band_energy_fraction"):
        assert key in rep
    assert rep["ratio_db"] == float("inf")
    assert rep["high_band_energy_fraction"] == pytest.approx(1.0)
    # the checkerboard mode sits at the Nyquist corner
    assert rep["high_freq_bin"] == {"iy": 6, "ix": 6}


def test_report_smooth_field_low_band_dominant():
    y, x = np.mgrid[0:32, 0:32]
    field = np.sin(np.pi * x / 32)
    rep = fourier_report(field)
    assert rep["low_band_energy_fraction"] > 0.99
    assert rep["ratio_db"] < 0.0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        fourier_checkerboard_ratio_db(np.ones(10))  # 1-D
    with pytest.raises(ValueError):
        fourier_checkerboard_ratio_db(np.ones((1, 5)))  # too small
    with pytest.raises(ValueError):
        fourier_checkerboard_ratio_db(np.full((4, 4), np.nan))
    with pytest.raises(ValueError):
        fourier_checkerboard_ratio_db(np.ones((4, 4)), low_frac=0.9, high_frac=0.5)


def test_ratio_monotone_in_checkerboard_content():
    # mixing in checkerboard content must raise the dB ratio
    y, x = np.mgrid[0:32, 0:32]
    smooth = np.sin(np.pi * x / 32)
    cb = ((x + y) % 2).astype(float)
    ratios = [fourier_checkerboard_ratio_db(smooth + a * (cb - 0.5)) for a in (0.0, 0.2, 0.8)]
    assert ratios[0] < ratios[1] < ratios[2]
    assert ratios[2] > 5.0
