"""Regression guard for benchmark TP-LAME-THICK-CYL (machine-registered gate).

The benchmark (``benchmarks/TP-LAME-THICK-CYL``) compares the FEM
thick-walled-cylinder solution against the exact Lame (1852) closed form
(Timoshenko & Goodier 1951, Sec. 26; Roark 7th ed., Table 12.1).  These tests
pin the acceptance gate so that any solver / case regression that pushes the
four benchmark quantities outside the 2% relative tolerance -- or that lets the
closed-form reference values drift from the machine-registered spec -- fails
CI.

The gate uses the standard superconvergent-point (mean-layer, pointwise-
consistent) comparison: the FEM wall-layer mean is compared against the Lame
value at the *same* mean radius, and the inner-wall displacement (FEM nodes sit
exactly on r = a) against the Lame value at r = a.  See the run.py docstring
for the reference-value provenance (the spec's numeric u(a) is the
plane-stress value; the plane-strain locator formula value is used).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "TP-LAME-THICK-CYL"


def _load_bench_module():
    """Load the benchmark run.py under a unique name (main() is __main__-guarded)."""
    spec = importlib.util.spec_from_file_location(
        "tp_lame_thick_cyl_bench", _BENCH_DIR / "run.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bench():
    return _load_bench_module()


@pytest.fixture(scope="module")
def main_case(bench):
    """The machine-registered spec case: 20x16 Hex8 SRI (320 elements)."""
    return bench.run_case(bench.N_RADIAL, bench.N_CIRC, bench.FORMULATION)


def test_lame_reference_values_match_spec(bench):
    """Closed-form references must equal the machine-registered spec values."""
    assert bench.REF["sigma_theta_at_inner_wall"] == pytest.approx(
        16666666.666666668, rel=1e-12
    )
    assert bench.REF["sigma_r_at_inner_wall"] == pytest.approx(-10000000.0, rel=1e-12)
    # plane-strain Lame displacement at r = a (the spec locator formula; the
    # spec's numeric 9.365079e-06 is the plane-stress value -- see run.py doc)
    assert bench.REF["u_at_inner_wall"] == pytest.approx(9.07936507936508e-06, rel=1e-12)
    assert bench.REF["sigma_theta_at_outer_wall"] == pytest.approx(
        6666666.666666667, rel=1e-12
    )


def test_benchmark_gate_four_quantities_within_two_percent(main_case):
    """All four benchmark quantities within the 2% spec tolerance (mean-layer)."""
    wl = main_case["wall"]
    u = main_case["u_at_inner_wall"]
    rel = {
        "sigma_theta_at_inner_wall": wl["sigma_theta_inner_mean_rel"],
        "sigma_r_at_inner_wall": wl["sigma_r_inner_mean_rel"],
        "u_at_inner_wall": u["rel_error"],
        "sigma_theta_at_outer_wall": wl["sigma_theta_outer_mean_rel"],
    }
    for name, value in rel.items():
        assert value <= 0.02, f"{name}: rel={value:.5f} exceeds 2% tolerance"


def test_benchmark_gate_pointwise_hoop_within_two_percent(main_case):
    """Max pointwise (superconvergent) hoop-stress error within 2%."""
    wl = main_case["wall"]
    assert wl["sigma_theta_max_pt_rel"] <= 0.02, (
        f"pointwise max hoop rel={wl['sigma_theta_max_pt_rel']:.5f} exceeds 2%"
    )


def test_benchmark_verdict_is_pass(main_case):
    """The assembled verdict must be PASS (primary gate + all four quantities)."""
    wl = main_case["wall"]
    u = main_case["u_at_inner_wall"]
    rel_error = {
        "sigma_theta_at_inner_wall": wl["sigma_theta_inner_mean_rel"],
        "sigma_r_at_inner_wall": wl["sigma_r_inner_mean_rel"],
        "u_at_inner_wall": u["rel_error"],
        "sigma_theta_at_outer_wall": wl["sigma_theta_outer_mean_rel"],
    }
    primary = rel_error["sigma_theta_at_inner_wall"]
    all_within = all(abs(v) <= 0.02 for v in rel_error.values())
    assert primary <= 0.02 and all_within, "benchmark gate not met"
