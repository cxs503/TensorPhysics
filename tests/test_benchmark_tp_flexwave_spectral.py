"""Regression guard for the TP-FLEXWAVE-SPECTRAL benchmark case.

The case verifies that a *genuine* Chebyshev spectral BVP for flexural-gravity
wave dispersion reproduces the closed-form relation
``omega^2 = (g k + D k^5/rho_w) tanh(k h)`` (Squire, Remote sensing of sea ice,
2007) within ``rel_tol = 1e-6``.

These tests pin the m29993 audit finding: the previous round's ``run.py`` was a
tautology (MOCK) that embedded the closed form as its eigenvalue-defining
surface row ``A[N,N]/B[N,N] = (g k + D k^5/rho_w) tanh(kh)``, so the 1e-16
agreement was circular and N-independent.  The guards here verify

1. the ``case.json`` reference against the independently recomputed closed form
   (guards against a silently edited reference),
2. the benchmark's ``solve_spectral`` (the genuine spectral BVP in
   ``tensorphysics.ice_wave.flexural``) against the reference within the
   pre-declared 1e-6 tolerance,
3. that the solver is *genuine*: the collocated depth mode shape satisfies the
   interior ODE ``(D^2 - k^2) phihat = 0`` and the rigid bottom
   ``phihat'(-h) = 0``, and the eigenvalue is N-dependent (real spectral
   convergence) rather than bit-identical across N (the tautology signature).
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib

import numpy as np
import pytest

from tensorphysics.ice_wave import flexural

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks" / "TP-FLEXWAVE-SPECTRAL" / "case.json"
RUN_PY = ROOT / "benchmarks" / "TP-FLEXWAVE-SPECTRAL" / "run.py"

K, H = 0.1, 10.0
RHO_W, G = 1025.0, 9.81
T_ICE, E, NU = 1.0, 5.0e9, 0.3
REL_TOL = 1e-6


def _load_run() -> object:
    """Import the benchmark ``run.py`` as a module (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location("tp_flexwave_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _closed_form_omega(k: float, h: float, D: float) -> float:
    """``omega = sqrt((g k + D k^5/rho_w) tanh(k h))`` (Squire 2007)."""
    return math.sqrt((G * k + D * k**5 / RHO_W) * math.tanh(k * h))


def _cheb_d1_d2(n: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev first/second-derivative matrices on [-h, 0] (node 0 = surface)."""
    nodes = np.cos(np.pi * np.arange(n + 1) / n)
    x = nodes.reshape(-1, 1)
    c = np.hstack([2.0, np.ones(n - 1), 2.0]) * (-1.0) ** np.arange(n + 1)
    dx = x - x.T
    D = np.outer(c, 1.0 / c) / (dx + np.eye(n + 1))
    D = D - np.diag(D.sum(axis=1))
    D1 = (2.0 / h) * D
    D2 = D1 @ D1
    return D1, D2


def test_case_reference_matches_recomputed_closed_form():
    """case.json ref must equal the closed form with the exact D from E/t/nu."""
    case = json.loads(CASE.read_text(encoding="utf-8"))
    ref = float(case["ref"]["omega"])
    D = flexural.flexural_rigidity(T_ICE, E, NU)
    assert D == pytest.approx(457875457.8754579, rel=1e-12)
    recomputed = _closed_form_omega(K, H, D)
    assert ref == pytest.approx(recomputed, rel=1e-12)
    assert float(case["tolerance"]["rel_tol"]) == REL_TOL


def test_benchmark_solve_spectral_matches_reference():
    """The benchmark's spectral BVP must hit the reference within 1e-6."""
    run = _load_run()
    D = flexural.flexural_rigidity(T_ICE, E, NU)
    omega_ref = _closed_form_omega(K, H, D)
    omega_num = run.solve_spectral(G, D, K, RHO_W, H, 32)
    rel_err = abs(omega_num - omega_ref) / omega_ref
    assert rel_err <= REL_TOL, f"rel_err={rel_err:.2e} > {REL_TOL:.0e}"


def test_mode_shape_is_genuine_bvp_solution():
    """The collocated mode shape must satisfy the interior ODE and rigid bottom.

    This is the core anti-tautology guard: in the m29982/m29993 MOCK the
    'mode shape' was never a solution of the BVP (the surface row alone fixed
    the eigenvalue); here the interior discretization must actually constrain
    the solution.
    """
    D = flexural.flexural_rigidity(T_ICE, E, NU)
    z, phat, slope, h_eff = flexural.spectral_mode_shape(K, H, n_modes=32)
    assert h_eff == pytest.approx(H, rel=1e-12)
    # surface normalisation phihat(0) = 1
    assert phat[0] == pytest.approx(1.0, abs=1e-10)

    D1, D2 = _cheb_d1_d2(32, H)
    interior = np.arange(1, 32)
    ode_resid = np.max(np.abs(D2[interior, :] @ phat - K**2 * phat[interior]))
    assert ode_resid < 1e-8, f"interior ODE residual too large: {ode_resid:.2e}"
    bottom_resid = abs(D1[32, :] @ phat)  # node 32 = z = -h
    assert bottom_resid < 1e-8, f"bottom BC residual too large: {bottom_resid:.2e}"

    # The eigenvalue must emerge from the surface slope, not a hardcoded tanh(kh)
    omega2_num = (D * K**4 + RHO_W * G) * slope / RHO_W
    omega2_ref = (G * K + D * K**5 / RHO_W) * math.tanh(K * H)
    assert abs(omega2_num - omega2_ref) / omega2_ref < 1e-6


def test_eigenvalue_is_n_dependent_not_tautology():
    """Real spectral convergence: the eigenvalue must vary with N.

    The m29982/m29993 MOCK produced bit-identical omega at N=16/32/64
    (rel_err 2.18e-16, N-independent) -- the signature of a hardcoded closed
    form.  A genuine spectral BVP shows N-dependent residuals: N=8 is still
    converging (rel_err ~5e-11) while N=16/32 sit at machine precision
    (~1e-14), so the coarse-N value must differ from the fine-N value.
    """
    run = _load_run()
    D = flexural.flexural_rigidity(T_ICE, E, NU)
    omega_ref = _closed_form_omega(K, H, D)
    omegas = [run.solve_spectral(G, D, K, RHO_W, H, n) for n in (8, 16, 32)]
    # Coarse N=8 is still converging: it must differ from the fine-N values.
    assert len({round(o, 10) for o in omegas}) >= 2, "N-independent omega = tautology"
    # All within the benchmark tolerance.
    for o in omegas:
        assert abs(o - omega_ref) / omega_ref <= REL_TOL
