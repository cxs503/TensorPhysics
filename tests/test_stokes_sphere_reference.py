"""Independent analytical-reference checks, not a FEM validation."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "TP-STOKES-SPHERE" / "stokes_reference.py"
_SPEC = importlib.util.spec_from_file_location("_tp_stokes_reference_only", _PATH)
_REFERENCE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_REFERENCE)
factor = _REFERENCE.stokes_container_factor


@pytest.mark.parametrize("x", [0.005, 0.1, 0.2, 0.5, 0.7, 0.9])
def test_drag_matches_independent_streamfunction_boundary_system(x):
    # Set a=U=mu=1. f(r)=A/r+B*r+C*r^2+D*r^4; u_r=2*f/r^2*cos(theta),
    # u_theta=-f'/r*sin(theta). Four no-slip boundary constraints; the
    # Stokeslet coefficient B gives F=8*pi*mu*B, hence K=4*B/3.
    L = 1 / x
    matrix = np.array([
        [1, 1, 1, 1], [-1, 1, 2, 4],
        [1/L, L, L**2, L**4], [-1/L**2, 1, 2*L, 4*L**3],
    ], dtype=float)
    _, B, _, _ = np.linalg.solve(matrix, [0.5, 1, 0, 0])
    assert factor(1, L) == pytest.approx(4*B/3, rel=2e-9)


def test_confinement_increases_drag_and_unbounded_limit():
    ratios = [factor(x, 1) for x in [1e-6, 0.005, 0.1, 0.5, 0.9, 0.999999]]
    assert ratios[0] == pytest.approx(1, abs=3e-6)
    assert all(1 < a < b for a, b in zip(ratios, ratios[1:]))
    assert ratios[-1] > 1e18


@pytest.mark.parametrize("a,L", [(0, 1), (-1, 1), (1, 1), (2, 1), (1, float('inf')), (float('nan'), 1)])
def test_invalid_radii_rejected(a, L):
    with pytest.raises(ValueError):
        factor(a, L)
