"""Invalid convergence controls must not create accepted root evidence."""
import math

import pytest

from tensorphysics.envelope.roots import bisect, bracket, brent, refine_bracket


@pytest.mark.parametrize("solver", [bisect, brent, refine_bracket])
@pytest.mark.parametrize("rtol", [math.inf, -math.inf, math.nan, -1.0])
def test_invalid_rtol(solver, rtol):
    with pytest.raises(ValueError):
        solver(lambda x: x*x - 2.0, 1.0, 2.0, rtol=rtol)


@pytest.mark.parametrize("solver", [bisect, brent, refine_bracket])
@pytest.mark.parametrize("maxiter", [-1, 0.5])
def test_invalid_budget_even_at_exact_endpoint(solver, maxiter):
    with pytest.raises(ValueError):
        solver(lambda x: x - 1.0, 1.0, 2.0, maxiter=maxiter)


@pytest.mark.parametrize("tol", [math.inf, -math.inf, math.nan, -1.0])
def test_invalid_scan_tolerance(tol):
    with pytest.raises(ValueError):
        bracket(lambda x: x - 0.5, (0.0, 0.5, 1.0), tol=tol)


def test_degenerate_path_validates_controls():
    with pytest.raises(ValueError):
        refine_bracket(lambda x: x - 1.0, 1.0, 1.0, rtol=math.inf)


def test_zero_tolerances_and_budget_remain_supported():
    assert bisect(lambda x: x - 1.0, 1.0, 2.0, rtol=0.0, maxiter=0).converged
    assert bracket(lambda x: x - 0.5, (0.0, 0.5, 1.0), tol=0.0) == ((0.5, 0.5),)
