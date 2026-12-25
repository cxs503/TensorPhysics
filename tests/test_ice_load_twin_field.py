"""Tests for the ice-load digital twin field-monitoring validation (m35094).

Covers:
  * the ported core module (regression: clean static case converges);
  * the field record generation (shape, manifest, dropout count);
  * the field validation (structure, criteria, twin-beats-baseline).

The field validation is a *synthetic field surrogate*: it validates graceful
degradation under declared sensor imperfections, not absolute accuracy against
a real vessel (WITHHELD).
"""
from __future__ import annotations

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))

from tensorphysics.ice_load_twin import (  # noqa: E402
    FieldScenario,
    HullGirder,
    IceLoadDigitalTwin,
    IceLoadPrior,
    StrainTransferTable,
    TwinConfig,
    default_field_scenario,
    generate_field_record,
    run_field_validation,
    strain_histories,
    window_features,
)


# ---------------------------------------------------------------------------
# ported core module (regression)
# ---------------------------------------------------------------------------


class TestPortedCore:
    def test_girder_frequency(self):
        g = HullGirder()
        # f_n is derived from EI and mass (not fitted); report #846 value.
        assert abs(g.f_n - 0.8483) < 1e-3
        assert len(g.sensors) == 5

    def test_clean_static_convergence(self):
        """A clean static record (no imperfections) must converge to truth."""
        g = HullGirder()
        p = IceLoadPrior()
        table = StrainTransferTable(g, x_frac_min=p.x_frac_min,
                                    x_frac_max=p.x_frac_max, l_ice=3.0)
        theta = p.theta_from_physical(8.0e6, 0.20, 0.85)
        data = strain_histories(theta, p, g, table, n_steps=40, win_seconds=8.0,
                                dt=0.05, sensor_noise_uE=1.5, model_err_sigma=0.0,
                                seed=123)
        twin = IceLoadDigitalTwin(girder=g, prior=p,
                                  config=TwinConfig(n_particles=1500, seed=123))
        n_per_win = 160
        main = data["main_sensor"]
        buf = np.zeros(0)
        for w in range(40):
            seg = data["raw"][w * n_per_win:(w + 1) * n_per_win, :]
            feat = window_features(seg, 0.05, main_sensor=main, freq_buffer=buf, n_buf=5)
            buf = feat["buffer"]
            twin.pf.step(feat["amp"], feat["f_obs"])
        s = twin.pf.summary()
        F_med = s["posterior"]["F"]["median"] / 1e6
        # clean case must be well within the 10% band (report #846: 2.07%)
        assert abs(F_med - 8.0) / 8.0 < 0.10


# ---------------------------------------------------------------------------
# field record generation
# ---------------------------------------------------------------------------


class TestFieldRecord:
    def setup_method(self):
        self.sc = default_field_scenario()
        self.g = HullGirder()
        self.p = IceLoadPrior()
        self.table = StrainTransferTable(self.g, x_frac_min=self.p.x_frac_min,
                                         x_frac_max=self.p.x_frac_max, l_ice=3.0)

    def test_manifest_declares_imperfections(self):
        m = self.sc.manifest()
        assert m["n_states"] == 4
        assert m["total_windows"] == 130
        assert len(m["bias_uE"]) == 5
        assert len(m["drift_uE_per_h"]) == 5
        assert 0.0 < m["dropout_prob"] < 1.0
        assert m["model_err_sigma"] == pytest.approx(0.18)

    def test_record_shape_and_dropout(self):
        rec = generate_field_record(self.sc, self.g, self.p, self.table)
        n_sensors = len(self.g.sensors)
        n_total = sum(s.n_windows for s in self.sc.states)
        assert rec["raw"].shape == (n_total * 160, n_sensors)
        assert len(rec["windows"]) == n_total
        assert len(rec["truth"]) == 4
        # dropouts are present (Bernoulli, p=0.10 over 130 windows)
        n_dropped = sum(1 for (_, _, w) in rec["windows"] if w is None)
        assert 0 < n_dropped < n_total
        # dropped windows are NaN in the raw array
        for (si, w, raw_win) in rec["windows"]:
            if raw_win is None:
                si_off = sum(s.n_windows for s in self.sc.states[:si])
                row = (si_off + w) * 160
                assert np.all(np.isnan(rec["raw"][row:row + 160, :]))

    def test_truth_known(self):
        rec = generate_field_record(self.sc, self.g, self.p, self.table)
        for tr in rec["truth"]:
            assert tr["F_MN"] > 0
            assert tr["f_Hz"] > 0
            assert 0.5 <= tr["x_frac"] <= 1.0
            assert tr["damage_rate_per_s"] > 0
            assert tr["remaining_life_years"] > 0


# ---------------------------------------------------------------------------
# field validation
# ---------------------------------------------------------------------------


class TestFieldValidation:
    @pytest.fixture(scope="class")
    def res(self):
        return run_field_validation(scenario=default_field_scenario())

    def test_structure(self, res):
        assert len(res["per_state_twin"]) == 4
        assert len(res["per_state_baseline"]) == 4
        assert "aggregate_twin" in res
        assert "aggregate_baseline" in res
        assert "criteria" in res
        assert "history" in res
        assert len(res["history"]) > 0

    def test_twin_beats_baseline(self, res):
        """The online twin must beat the uncalibrated prior (criterion e)."""
        assert res["criteria"]["e_twin_beats_baseline"]
        assert res["aggregate_twin"]["F_err_mean"] < res["aggregate_baseline"]["F_err_mean"]

    def test_criteria_keys(self, res):
        for k in ("a_F_err_all_lt_10pct", "b_strain_err_all_lt_10pct",
                  "c_damage_rate_err_lt_25pct", "d_life_err_lt_25pct",
                  "e_twin_beats_baseline", "f_dropout_robust"):
            assert k in res["criteria"]
            assert isinstance(res["criteria"][k], bool)

    def test_errors_bounded(self, res):
        """Errors must be finite and non-negative (no NaN/inf leakage)."""
        for r in res["per_state_twin"] + res["per_state_baseline"]:
            for k in ("F_err", "f_err", "x_err", "strain_err_max",
                      "damage_rate_err"):
                assert np.isfinite(r[k]) and r[k] >= 0

    def test_data_only_isolates_model_error(self):
        """Data-only (model_err=0) vs full-field: both degrade, twin beats base."""
        sc_full = default_field_scenario()
        sc_data = default_field_scenario()
        sc_data.model_err_sigma = 0.0
        r_full = run_field_validation(scenario=sc_full)
        r_data = run_field_validation(scenario=sc_data)
        # both scenarios: twin beats the baseline
        assert r_full["criteria"]["e_twin_beats_baseline"]
        assert r_data["criteria"]["e_twin_beats_baseline"]
        # both degrade relative to the ideal 2.07% (report #846)
        assert r_full["aggregate_twin"]["F_err_mean"] > 0.02
        assert r_data["aggregate_twin"]["F_err_mean"] > 0.02
