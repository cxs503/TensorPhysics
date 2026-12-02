"""Regression guard for benchmark TP-MASS-CONSERVE-COUPLE.

The coupled two-reservoir field-exchange layer (TensorPhysics orchestration:
``Simulation`` + ``CouplingManager`` + ``FieldStore``) must conserve total mass
exactly over a multi-step run.  The gate is ``|relative_total_mass_drift| <= 1e-9``
(the spec's ``rel_tol``; the reference is the exact zero, so the meaningful
comparison is the absolute drift of the already-normalised quantity).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
_BENCH = Path(__file__).resolve().parent.parent / "benchmarks" / "TP-MASS-CONSERVE-COUPLE"
for _p in (_SRC, _BENCH):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run as bench_run  # noqa: E402  (benchmark entry point)


def test_two_reservoir_total_mass_is_conserved_to_round_off():
    """The spec case: 1000 steps at dt=0.01 must conserve total mass to 1e-9."""
    r = bench_run.run_benchmark(steps=1000, dt=0.01)
    assert r["steps"] == 1000
    assert r["state"] == "finished"
    assert r["relative_total_mass_drift"] <= 1e-9
    assert r["max_relative_drift"] <= 1e-9
    # the receiver's increment is bit-for-bit the donor's decrement
    assert r["exchange_balance_abs"] == 0.0
    # one publication per step
    assert r["field_version"] == 1000


def test_conservation_is_exact_invariant_not_step_count_tuned():
    """Drift must stay at round-off level as the run is lengthened."""
    for steps in (10, 100, 1000, 10000):
        r = bench_run.run_benchmark(steps=steps, dt=0.01)
        assert r["relative_total_mass_drift"] <= 1e-9
        assert r["exchange_balance_abs"] == 0.0
        assert r["field_version"] == steps


def test_conservation_is_independent_of_dt_and_initial_mass():
    """Drift must stay at round-off level across dt and initial-mass settings."""
    for dt in (0.001, 0.01, 0.1):
        r = bench_run.run_benchmark(steps=1000, dt=dt)
        assert r["relative_total_mass_drift"] <= 1e-9
        assert r["exchange_balance_abs"] == 0.0
    for mass0 in (1.0, 100.0, 1e6):
        r = bench_run.run_benchmark(steps=1000, dt=0.01, mass0=mass0)
        assert r["relative_total_mass_drift"] <= 1e-9
        assert r["exchange_balance_abs"] == 0.0
