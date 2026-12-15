"""Regression for invalid conservation evidence (not a solver accuracy test)."""
import math
from dataclasses import replace

import pytest
from tensorphysics.failure_handoff import HandoffGateError, per_face_area_gate
from tensorphysics.failure_handoff.conservation import _relative_error


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
@pytest.mark.parametrize("side", [0, 1])
def test_invalid_measurement(bad, side):
    v = [1.0, 1.0]
    v[side] = bad
    with pytest.raises(HandoffGateError):
        _relative_error(*v)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
def test_invalid_scale(bad):
    with pytest.raises(HandoffGateError):
        _relative_error(1.0, 2.0, scale=bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_per_face_gate_rejects_invalid_area(failure_handoff_run, bad):
    fragments = list(failure_handoff_run.fragment_set.fragments)
    assert fragments
    fragments[-1] = replace(fragments[-1], area_m2=bad)
    mutated = replace(failure_handoff_run.fragment_set, fragments=fragments)
    with pytest.raises(HandoffGateError, match="conservation measurement"):
        per_face_area_gate(failure_handoff_run.packet, mutated)


@pytest.mark.parametrize("a,b,scale,expected", [
    (0., 0., None, 0.),
    (1., 1., None, 0.),
    (1., 0., None, 1.),
    (1., 1.02, 1., 0.02),
    (1., 2., 0., 0.5),
])
def test_valid(a, b, scale, expected):
    assert _relative_error(a, b, scale=scale) == pytest.approx(expected)
