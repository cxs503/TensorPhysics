"""Nonfinite evidence must not disappear during coupled-case aggregation."""
import pytest
from tensorphysics.lbm_dem_momentum import acceptance as a


def _record():
    cases = {
        n: dict(momentum_residual=1e-13, energy_residual=0.01,
                consistency_residual=0.01, max_mach=0.02, mass_drift=-0.001)
        for n in a.COUPLED_CASES
    }
    cases["negative_control_lbm_only"] = {"momentum_residual": 1e-14}
    return {"cases": cases, "grid": {"order_p": 1.5, "dx": [0.2, 0.1, 0.05]}}


def _outcomes(record):
    report = a.evaluate(record)
    return report, {o.criterion.id: o for o in report.outcomes}


@pytest.mark.parametrize("case", a.COUPLED_CASES)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "0.0"])
def test_invalid_member_withholds_mandatory_gates(case, bad):
    record = _record()
    record["cases"][case]["momentum_residual"] = bad
    report, outcomes = _outcomes(record)
    assert outcomes["mom-conservation"].outcome == a.WITHHELD
    assert outcomes["residual-separation"].outcome == a.WITHHELD
    assert report.verdict == a.WITHHELD


@pytest.mark.parametrize("case", a.COUPLED_CASES)
def test_nonfinite_energy_withheld(case):
    record = _record()
    record["cases"][case]["energy_residual"] = float("nan")
    report, outcomes = _outcomes(record)
    assert outcomes["energy-conservation"].outcome == a.WITHHELD
    assert outcomes["residual-separation"].outcome == a.WITHHELD
    assert report.verdict == a.WITHHELD


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True, "0.0"])
def test_invalid_negative_control(bad):
    record = _record()
    record["cases"]["negative_control_lbm_only"]["momentum_residual"] = bad
    report, outcomes = _outcomes(record)
    assert outcomes["negative-control"].outcome == a.WITHHELD
    assert report.verdict == a.WITHHELD


def test_valid_measurements_and_real_leak():
    record = _record()
    report, outcomes = _outcomes(record)
    assert report.verdict == a.PASS
    assert outcomes["mass-drift"].value == pytest.approx(0.001)
    assert report.digest == a.CRITERIA_DIGEST
    record["cases"][a.COUPLED_CASES[-1]]["momentum_residual"] = 0.01
    report, outcomes = _outcomes(record)
    assert outcomes["mom-conservation"].outcome == a.FAIL
    assert report.verdict == a.FAIL
