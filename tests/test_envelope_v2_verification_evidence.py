"""Regression for truthful interval verification; exercise the real engine."""
import pytest

from tensorphysics.envelope.case import case_from_dict
from tensorphysics.envelope.subgrid import ResolutionPolicy
from tensorphysics.envelope.v2 import window_1d_v2


def interval_case():
    return case_from_dict({
        "case_id": "verification_interval",
        "mode": "interval",
        "axes": [{"name": "alpha", "lo": 0.0, "hi": 1.0}],
        "conditions": [{"label": "one", "params": {}}],
        "constraints": [
            {"id": "left", "kind": "inequality", "side": "ge",
             "value": {"op": "sub", "a": {"op": "var", "name": "alpha"},
                       "b": {"op": "const", "value": 0.25}}},
            {"id": "right", "kind": "inequality", "side": "ge",
             "value": {"op": "sub", "a": {"op": "const", "value": 0.75},
                       "b": {"op": "var", "name": "alpha"}}},
        ],
        "anchor": {"alpha": 0.5},
    }, source="<analytic interval>")


def run(case, **kwargs):
    return window_1d_v2(
        case.constraints, case.base_params("one"), case.axes[0],
        n=17, **kwargs,
    )


def test_real_refinement_before_verified():
    case = interval_case()
    raw = run(case, verify=False)
    result = run(case, verify=True)
    assert not raw.verified
    assert result.verified
    assert result.attempts == 2
    assert result.n_evals > raw.n_evals
    assert len(result.intervals) == 1
    assert result.intervals[0].lo == pytest.approx(0.25, abs=1e-9)
    assert result.intervals[0].hi == pytest.approx(0.75, abs=1e-9)
    assert result.width == pytest.approx(0.5, abs=1e-9)


def test_exhausted_resolution_cannot_be_verified():
    result = run(interval_case(), verify=True,
                 policy=ResolutionPolicy(max_refine_evals=0))
    assert result.resolution is not None
    assert result.resolution.budget_exhausted
    assert not result.resolution.resolved
    assert not result.verified
