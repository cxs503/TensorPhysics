"""Tests for the ice-load compressed-sensing reconstruction benchmark (R73).

Verifies:
  * the DCT basis is orthonormal (x = D c  <=>  c = D.T x),
  * the synthetic ice-load signal is K-sparse (top-K DCT energy >= 90%),
  * the bandlimited L1+debias reconstruction meets the <10% criterion at the
    synthetic reference (M=20, K=10, sigma=1%),
  * the reconstruction error decreases monotonically with M in {5,10,20,40},
  * the full-measurement baseline is a valid compression-ratio comparison,
  * every criterion number is read from comparison.json (no hand-copy).
"""

import json
import os
import sys

import numpy as np
import pytest
from scipy.fft import idct

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks",
                                "verified", "ice_compressed_sensing"))
from run_benchmark import (
    dct_matrix,
    dct_coefficients,
    top_k_energy_fraction,
    gauss_pulse,
    gaussian_sensing,
    add_measurement_noise,
    bandlimited_l1_debias,
    l2_rel_error,
    make_figure,
    N, K, B, SIGMA,
)

BENCH_DIR = os.path.join(os.path.dirname(__file__), "..", "benchmarks",
                         "verified", "ice_compressed_sensing")


@pytest.fixture(scope="module")
def comparison_result():
    json_path = os.path.join(BENCH_DIR, "comparison.json")
    figure_path = os.path.join(BENCH_DIR, "reconstruction_error_curve.png")
    with open(json_path) as f:
        result = json.load(f)
    if not os.path.exists(figure_path):
        make_figure(result, figure_path)
    return result, figure_path


def test_dct_basis_orthonormal():
    D = dct_matrix(64)
    assert np.max(np.abs(D.T @ D - np.eye(64))) < 1e-12
    assert np.max(np.abs(D @ D.T - np.eye(64))) < 1e-12


def test_synthetic_signal_is_k_sparse():
    rng = np.random.default_rng(0)
    q = gauss_pulse(64, 20.0, 5.0)
    c = dct_coefficients(q)
    frac = top_k_energy_fraction(c, K)
    assert frac >= 0.90, f"top-{K} energy {frac:.4f} < 0.90"


def test_bandlimited_reconstruction_meets_10pct_at_M20():
    rng = np.random.default_rng(1)
    D = dct_matrix(N)
    M = 20
    Phi = gaussian_sensing(M, N, rng)
    A = Phi @ D
    q = gauss_pulse(N, 20.0, 5.0)
    y = Phi @ q
    y_n = add_measurement_noise(y, SIGMA, rng)
    lam = np.sqrt(2 * np.log(B)) * SIGMA * np.linalg.norm(y) / np.sqrt(M)
    c_hat = bandlimited_l1_debias(y_n, A, B, K, lam)
    q_hat = idct(c_hat, norm="ortho")
    err = l2_rel_error(q_hat, q)
    assert err < 0.10, f"reconstruction error {err:.4f} >= 10%"


def test_comparison_json_criteria_pass(comparison_result):
    """All criterion numbers are read from comparison.json (no hand-copy)."""
    result, _ = comparison_result
    crit = result["criteria"]
    assert crit["a_recon_error_lt_10pct_at_M20"]["pass"] is True
    assert crit["a_recon_error_lt_10pct_at_M20"]["value_median"] < 0.10
    assert crit["b_sparsity_topK_energy_ge_90pct"]["pass"] is True
    assert crit["b_sparsity_topK_energy_ge_90pct"]["value"] >= 0.90
    assert crit["c_monotonic_decrease_M_sweep"]["pass"] is True
    seq = crit["c_monotonic_decrease_M_sweep"]["median_sequence"]
    assert all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
    assert crit["d_full_baseline_compression_tradeoff"]["pass"] is True
    assert crit["d_full_baseline_compression_tradeoff"]["compression_ratio"] == 64 / 20


def test_figure_exists(comparison_result):
    _, path = comparison_result
    assert os.path.exists(path), "reconstruction_error_curve.png missing"
    assert os.path.getsize(path) > 10_000
