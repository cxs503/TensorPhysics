import math

import pytest

from tensorphysics.suboff_evidence_metrics import forward_history_error, relative_error


@pytest.mark.parametrize("value,reference", [(float("nan"), 1.0), (1.0, float("nan")), (float("inf"), 1.0), (1.0, float("inf")), (1.0, 0.0), (1e308, -1e308)])
def test_invalid_relative_evidence(value, reference):
    with pytest.raises(ValueError):
        relative_error(value, reference)


@pytest.mark.parametrize("values,references", [([1.0, float("nan")], [1.0, 1.0]), ([1.0, 2.0], [1.0, 0.0]), ([1.0, 2.0], [1.0, float("nan")]), ([1.0], [1.0, 2.0]), ([], [])])
def test_invalid_history(values, references):
    with pytest.raises(ValueError):
        forward_history_error(values, references)


def test_finite_controls():
    assert relative_error(0.0, 0.0) == 0.0
    assert relative_error(-3.0, -2.0) == 0.5
    assert forward_history_error([0.0, -3.0, 2.0], [0.0, -2.0, 2.0]) == 0.5
    assert math.isfinite(relative_error(1.001, 1.0))
