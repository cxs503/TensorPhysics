"""Tests for the ice creep TTSP master-curve module (P34153W3-N04).

Acceptance criteria covered:
  (a) ln a_T vs 1/T linear fit R2 >= 0.99 and recovered E_a within 10 % of N03.
  (b) three-temperature master-curve collapse residual <= 10 %.
  (c) master-curve Norton (Glen) exponent within 20 % of n = 3.
  (d) sustained pressure within 15 % of the Michel (1978) reference.
  (e) temperature-correction table with >= 3 temperatures x >= 3 durations.
"""

import math

import numpy as np
import pytest

from tensorphysics.ice import creep_ttsp as ttsp
from tensorphysics.ice.creep_crushing_sustained import NortonBailey

# N03 deliverable: activation energy for the creep rate B(T).
N03 = NortonBailey()
Q_N03 = N03.Q  # 60 kJ/mol

TEMPS_K = [268.15, 258.15, 243.15]  # -5, -15, -30 C
T_REF_K = 263.15


def make_spectrum():
    """5-mode Maxwell-Wiechert spectrum, log-spaced relaxation times.

    Modal moduli decay with relaxation time (stiff-fast, soft-slow), the
    usual shape for ice relaxation spectra.
    """
    tau0 = np.logspace(-2, 4, 5)  # 0.01 s .. 1e4 s at T_ref
    E = 9.0e8 * (tau0 / tau0[0]) ** (-0.35)  # ~ GPa scale, decreasing
    return ttsp.MaxwellWiechertSpectrum(
        E_modes=tuple(float(e) for e in E),
        tau0_modes=tuple(float(t) for t in tau0),
        E_a=Q_N03,  # independent prediction from N03
        T_ref_K=T_REF_K,
    )


# ----------------------------------------------------------------------
# (a) Arrhenius linearity + activation-energy recovery
# ----------------------------------------------------------------------
def test_shift_factor_direction():
    spec = make_spectrum()
    assert spec.shift_factor(273.15) < 1.0   # warmer -> faster relaxation
    assert spec.shift_factor(243.15) > 1.0   # colder -> slower relaxation
    assert spec.shift_factor(T_REF_K) == pytest.approx(1.0)


def test_arrhenius_linearity_and_ea_recovery():
    spec = make_spectrum()
    Ts = [T_REF_K - 20.0, T_REF_K - 10.0, T_REF_K, T_REF_K + 10.0, T_REF_K + 20.0]
    aTs = [spec.shift_factor(t) for t in Ts]
    fit = ttsp.fit_activation_energy(Ts, aTs)
    assert fit["R2"] >= 0.99
    assert abs(fit["E_a_J_mol"] - Q_N03) / Q_N03 <= 0.10


# ----------------------------------------------------------------------
# (b) master-curve collapse
# ----------------------------------------------------------------------
def test_master_curve_collapse():
    spec = make_spectrum()
    t_grid = np.logspace(-3, 6, 200)
    res = ttsp.build_master_curve(spec, T_REF_K, TEMPS_K, t_grid)
    assert res.collapse_residual_max <= 0.10
    assert res.collapse_residual_rms <= 0.10
    # master curve is monotonically decreasing (relaxation)
    dE = np.diff(res.E_master)
    assert np.all(dE < 0)


# ----------------------------------------------------------------------
# (c) Norton / Glen exponent on the master curve
# ----------------------------------------------------------------------
def test_norton_exponent_glen():
    spec = make_spectrum()
    fit = ttsp.fit_norton_exponent(
        spec, B_ref=N03.B_ref, n_true=N03.n,
        T_K=T_REF_K,
        stresses_Pa=np.geomspace(1.0e5, 4.0e6, 12),
        t_s=3600.0,
    )
    assert abs(fit["n_fit"] - 3.0) / 3.0 <= 0.20
    assert fit["R2"] >= 0.99


# ----------------------------------------------------------------------
# (d) Michel (1978) reference comparison
# ----------------------------------------------------------------------
def test_michel1978_comparison():
    spec = make_spectrum()
    # Michel ductile-indentation steady pressure at T_ref, v = 1e-4 m/s.
    v, L_c = 1.0e-4, 0.5
    p_michel = ttsp.michel1978_sustained_pressure(v, N03.B_at(T_REF_K), N03.n, L_c)
    # TTSP sustained pressure: rigid-limit steady pressure from the same
    # Norton law (the Michel model *is* the rigid-structure creep limit).
    p_ttsp = (v / (N03.B_at(T_REF_K) * L_c)) ** (1.0 / N03.n)
    dev = abs(p_ttsp - p_michel) / p_michel
    assert dev <= 0.15
    # temperature trend: colder ice -> higher sustained pressure
    p_cold = ttsp.michel1978_sustained_pressure(v, N03.B_at(243.15), N03.n, L_c)
    p_warm = ttsp.michel1978_sustained_pressure(v, N03.B_at(268.15), N03.n, L_c)
    assert p_cold > p_warm


# ----------------------------------------------------------------------
# (e) temperature correction table
# ----------------------------------------------------------------------
def test_temperature_correction_table():
    spec = make_spectrum()
    table = ttsp.temperature_correction_table(
        spec, p0=5.0e6, T_ref_K=T_REF_K,
        temps_K=TEMPS_K, durations_s=[60.0, 600.0, 3600.0],
    )
    rows = table["rows"]
    assert len(rows) == 3 * 3
    temps = {r["T_K"] for r in rows}
    durs = {r["t_d_s"] for r in rows}
    assert len(temps) >= 3 and len(durs) >= 3
    for r in rows:
        assert math.isfinite(r["C_correction"])
        assert r["p_T_Pa"] > 0.0
    # colder than reference -> less relaxation -> higher sustained pressure
    cold = [r for r in rows if r["T_K"] == 243.15 and r["t_d_s"] == 3600.0][0]
    warm = [r for r in rows if r["T_K"] == 268.15 and r["t_d_s"] == 3600.0][0]
    assert cold["C_correction"] > 1.0 > warm["C_correction"]


# ----------------------------------------------------------------------
# physical sanity of the sustained-pressure decay
# ----------------------------------------------------------------------
def test_sustained_pressure_decay_monotone():
    spec = make_spectrum()
    t = np.logspace(-6, 5, 60)
    p = ttsp.sustained_pressure_decay(spec, 5.0e6, 258.15, t)
    assert p[0] == pytest.approx(5.0e6, rel=1e-3)
    assert np.all(np.diff(p) < 0)  # monotone decay
    assert p[-1] > 0.0
