"""Bisection evidence reports performed iterations, not the allowed budget."""
import math

import pytest

from tensorphysics.envelope.roots import bisect


@pytest.mark.parametrize("rtol,maxiter", [(1e-6, 200), (1e-12, 200), (1e-15, 3), (1e-15, 0)])
def test_bisection_iteration_evidence(rtol, maxiter):
    calls = []

    def f(x):
        calls.append(x)
        return x*x - 2.0

    result = bisect(f, 1.0, 2.0, rtol=rtol, maxiter=maxiter)
    # Two endpoint evaluations plus one final midpoint evaluation are not loop iterations.
    assert result.iterations == len(calls) - 3
    assert 0 <= result.iterations <= maxiter
    if maxiter == 200:
        assert result.converged
        assert abs(result.x - math.sqrt(2.0)) <= 2*rtol
    else:
        assert not result.converged


def test_bisection_exact_midpoint():
    result = bisect(lambda x: x - 0.5, 0.0, 1.0)
    assert result.iterations == 1
    assert result.converged and result.residual == 0.0
