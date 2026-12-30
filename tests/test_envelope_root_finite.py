"""Nonfinite root evidence must never pass the envelope solver."""
import math

import pytest

from tensorphysics.envelope.roots import bisect, bracket, brent, refine_bracket


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("solver", [bisect, brent, refine_bracket])
def test_nonfinite_interior_rejected(solver, bad):
    def margin(x):
        return bad if x == 0.5 else x - 0.5

    with pytest.raises(ValueError, match="not finite"):
        solver(margin, 0.0, 1.0)


@pytest.mark.parametrize("solver", [bisect, brent, refine_bracket])
def test_nonfinite_endpoint_even_when_other_endpoint_is_root(solver):
    with pytest.raises(ValueError, match="not finite"):
        solver(lambda x: 0.0 if x == 0.0 else math.nan, 0.0, 1.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_grid_sample_rejected(bad):
    with pytest.raises(ValueError, match="not finite"):
        bracket(lambda x: bad if x == 0.5 else x - 0.5, (0.0, 0.5, 1.0))


def test_degenerate_nonfinite_root_rejected():
    with pytest.raises(ValueError, match="not finite"):
        refine_bracket(lambda x: math.nan, 0.5, 0.5)


@pytest.mark.parametrize("solver", [bisect, brent, refine_bracket])
def test_finite_analytic_root_unchanged(solver):
    result = solver(lambda x: x*x - 2.0, 1.0, 2.0)
    assert result.converged
    assert abs(result.x - math.sqrt(2.0)) <= 1e-12
    assert abs(result.residual) <= 1e-12
