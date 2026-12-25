"""Regression guard for the TP-FLEXWAVE-DISPERSION benchmark (m35256, round 1).

Pins:
1. the ``case.json`` reference against an independently recomputed closed form
   (guards against a silently edited reference);
2. the genuine spectral BVP gate (N=32) against the reference within the
   pre-declared rel_tol = 1e-6;
3. anti-tautology: the eigenvalue is N-dependent (real spectral convergence),
   and the collocated mode shape satisfies the interior ODE normalisation
   phat(0)=1 and the rigid bottom phat'(-h)=0.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib

import numpy as np

from tensorphysics.ice_wave import flexural

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks" / "TP-FLEXWAVE-DISPERSION" / "case.json"
RUN_PY = ROOT / "benchmarks" / "TP-FLEXWAVE-DISPERSION" / "run.py"

K, H = 0.1, 10.0
RHO_W, G = 1025.0, 9.81
T_ICE, E, NU = 1.0, 5.0e9, 0.3
REL_TOL = 1e-6


def _load_run() -> object:
    spec = importlib.util.spec_from_file_location("tp_flexwave_disp_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _ref_omega(D: float) -> float:
    return math.sqrt((G * K + D * K**5 / RHO_W) * math.tanh(K * H))


def test_case_reference_matches_independent_recomputation() -> None:
    case = json.loads(CASE.read_text())
    D = flexural.flexural_rigidity(T_ICE, E, NU)
    omega_ref = _ref_omega(D)
    spec_ref = case["ref"][0]["value"]
    # Spec ref (rounded D in locator) must agree with the exact-D value.
    assert abs(spec_ref - omega_ref) / omega_ref < 1e-6
    assert case["tolerance"]["rel_tol"] == REL_TOL


def test_gate_within_tolerance_and_anti_tautology() -> None:
    run = _load_run()
    D = flexural.flexural_rigidity(T_ICE, E, NU)
    omega_ref = _ref_omega(D)
    omegas = {}
    for n in (8, 16, 32):
        omegas[n] = run.solve_spectral(G, D, K, RHO_W, H, n)
    # Gate (N=32) within the pre-declared tolerance.
    rel_err = abs(omegas[32] - omega_ref) / omega_ref
    assert rel_err <= REL_TOL
    # Anti-tautology: N-dependent eigenvalue (a tautology is bit-identical).
    assert len({omegas[8], omegas[16], omegas[32]}) >= 2
    assert abs(omegas[8] - omega_ref) / omega_ref > 1e-12  # N=8 visibly off


def test_mode_shape_satisfies_bvp_constraints() -> None:
    z, phat, slope, h_eff = flexural.spectral_mode_shape(K, H, n_modes=32)
    assert abs(z[0]) < 1e-14 and abs(z[-1] + H) < 1e-12
    assert abs(phat[0] - 1.0) < 1e-12  # surface normalisation
    _, Dmat = flexural._cheb(32)
    D1 = (2.0 / h_eff) * np.eye(33)
    assert abs(float((D1 @ Dmat @ phat)[-1])) < 1e-10  # rigid bottom
    assert abs(slope - K * math.tanh(K * H)) / (K * math.tanh(K * H)) < 1e-10
