"""Field-monitoring-data validation for the ice-load digital twin (m35094).

Report #846 validated the twin on an *idealized* synthetic record: one static
ice condition, zero sensor bias, no dropouts, correctly-specified transfer
function.  The remaining material gap is validation against **field-like**
monitoring data, i.e. a record with the imperfections a real HSMS (Hull
Structural Monitoring System) stream has.  This module closes that gap.

Design
------
The "field" record is produced by the *same physical chain* as the twin's
forward model (so the ground truth is known exactly), and the imperfections
are injected **at the sensor level, after the physics**, and are all declared
in the dataset ``manifest``:

1. **per-gauge calibration bias** -- a fixed offset per strain gauge (µε),
   the residual of the gauge calibration;
2. **slow sensor drift** -- a linear ramp per gauge (µε/h), thermal / ageing;
3. **window dropouts** -- Bernoulli communication loss (the window is missing);
4. **non-stationary ice** -- the ice condition (F, f, x/L) steps between
   declared ice states along the record, so the online filter must *track*.

The twin is then run online on the field record and every estimate is scored
against the declared ground truth.  A **baseline** (the uncalibrated prior
median, i.e. "no twin") is scored on the *same* record to quantify the value
of online calibration under field conditions.

Honesty boundary
----------------
This is a **synthetic field surrogate**, not a real ship's HSMS record.  It
validates that the twin degrades *gracefully and predictably* under field
imperfections (bias / drift / dropout / non-stationarity).  It does **not**
validate absolute accuracy against a real vessel -- that remains WITHHELD
until a real monitoring campaign is available.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .fatigue import FatigueAssessment, SECONDS_PER_YEAR
from .ice_load import (
    PEAK_FACTOR,
    SENSOR_NOISE_UE,
    ForwardModel,
    IceLoadPrior,
    strain_histories,
)
from .structure import HullGirder, StrainTransferTable, dynamic_amplification
from .twin import MPA_PER_UE, IceLoadDigitalTwin, TwinConfig

__all__ = [
    "IceState",
    "FieldScenario",
    "default_field_scenario",
    "generate_field_record",
    "run_field_validation",
]


# ---------------------------------------------------------------------------
# scenario definition
# ---------------------------------------------------------------------------


@dataclass
class IceState:
    """One declared ice condition (a segment of the field record)."""
    label: str
    F_MN: float          # ice crushing force peak median [MN]
    f_Hz: float          # ice crushing frequency [Hz]
    x_frac: float        # resultant position x/L [-]
    n_windows: int       # number of 8 s windows in this segment


@dataclass
class FieldScenario:
    """A field-like monitoring scenario: ice states + declared sensor defects."""
    states: List[IceState]
    # sensor-level imperfections (declared, injected after the physics)
    bias_uE: np.ndarray                 # per-gauge fixed offset [µε]
    drift_uE_per_h: np.ndarray          # per-gauge slow drift [µε/h]
    dropout_prob: float = 0.10          # Bernoulli window dropout probability
    model_err_sigma: float = 0.18       # transfer-function model error (AR1)
    sensor_noise_uE: float = SENSOR_NOISE_UE
    win_seconds: float = 8.0
    dt: float = 0.05
    seed: int = 20261225
    # online filter tracking configuration (process noise in log-F, log-f, x)
    process_noise: tuple = (0.04, 0.015, 0.008)
    n_particles: int = 2000

    def manifest(self) -> Dict[str, Any]:
        """Declared imperfections (for the report's honesty section)."""
        return {
            "n_states": len(self.states),
            "states": [
                {"label": s.label, "F_MN": s.F_MN, "f_Hz": s.f_Hz,
                 "x_frac": s.x_frac, "n_windows": s.n_windows}
                for s in self.states
            ],
            "total_windows": int(sum(s.n_windows for s in self.states)),
            "win_seconds": self.win_seconds,
            "dt": self.dt,
            "bias_uE": [float(b) for b in self.bias_uE],
            "drift_uE_per_h": [float(d) for d in self.drift_uE_per_h],
            "dropout_prob": float(self.dropout_prob),
            "model_err_sigma": float(self.model_err_sigma),
            "sensor_noise_uE": float(self.sensor_noise_uE),
            "process_noise": list(self.process_noise),
            "n_particles": int(self.n_particles),
            "seed": int(self.seed),
        }


def default_field_scenario() -> FieldScenario:
    """A realistic Arctic-transit monitoring scenario (4 ice states).

    The states span the prior support and include a high-amplitude ridge
    ramming event (F = 14 MN > 12 MN design) to exercise the fatigue /
    operation-advice path under field conditions.
    """
    states = [
        IceState("level_ice",       F_MN=6.0,  f_Hz=0.20, x_frac=0.85, n_windows=40),
        IceState("brash_ice",       F_MN=5.0,  f_Hz=0.45, x_frac=0.75, n_windows=30),
        IceState("ridge_ramming",   F_MN=14.0, f_Hz=0.15, x_frac=0.90, n_windows=30),
        IceState("level_ice_heavy", F_MN=11.0, f_Hz=0.25, x_frac=0.80, n_windows=30),
    ]
    # per-gauge calibration bias [µε] (residual of gauge calibration, ±2 µε class)
    bias = np.array([0.0, 1.2, -0.8, 0.5, -1.5])
    # slow drift [µε/h] (thermal / ageing, 0.1-0.3 µε/h class)
    drift = np.array([0.0, 0.2, -0.1, 0.15, 0.1])
    return FieldScenario(states=states, bias_uE=bias, drift_uE_per_h=drift)


# ---------------------------------------------------------------------------
# field record generation
# ---------------------------------------------------------------------------


def generate_field_record(
    scenario: FieldScenario,
    girder: HullGirder,
    prior: IceLoadPrior,
    table: StrainTransferTable,
) -> Dict[str, Any]:
    """Generate the raw field strain record with the declared imperfections.

    Returns a dict with:
      ``windows``  -- list of ``(state_idx, win_in_state, raw_window | None)``
                      (``None`` = dropped window);
      ``raw``      -- concatenated raw array ``(n_total_samples, n_sensors)``
                      with dropped windows set to NaN;
      ``truth``    -- per-state ground truth (F, f, x, daf, transfer, main
                      sensor strain amplitude, damage rate, remaining life);
      ``manifest`` -- the declared imperfections.
    """
    n_sensors = len(girder.sensors)
    n_per_win = int(round(scenario.win_seconds / scenario.dt))
    fa = FatigueAssessment(scf_hotspot=2.5)

    windows: List[tuple] = []
    raw_blocks: List[np.ndarray] = []
    truth: List[Dict[str, Any]] = []
    t_hours = 0.0  # running clock for the drift ramp

    for si, st in enumerate(scenario.states):
        theta = prior.theta_from_physical(st.F_MN * 1e6, st.f_Hz, st.x_frac)
        data = strain_histories(
            theta, prior, girder, table,
            n_steps=st.n_windows, win_seconds=scenario.win_seconds,
            dt=scenario.dt, sensor_noise_uE=scenario.sensor_noise_uE,
            model_err_sigma=scenario.model_err_sigma,
            seed=scenario.seed + 101 * si,
        )
        raw = data["raw"]  # (n_samples, n_sensors)
        # --- sensor-level imperfections (after the physics) ---------------
        # 1. fixed per-gauge bias
        raw = raw + scenario.bias_uE[None, :]
        # 2. slow drift ramp (linear in the running clock)
        t = np.arange(raw.shape[0]) * scenario.dt
        drift_uE = scenario.drift_uE_per_h[None, :] * (t_hours + t / 3600.0)[:, None]
        raw = raw + drift_uE
        t_hours += raw.shape[0] * scenario.dt / 3600.0

        # 3. Bernoulli window dropout
        rng = np.random.default_rng(scenario.seed + 733 * si + 1)
        keep = rng.random(st.n_windows) >= scenario.dropout_prob
        block = np.empty((st.n_windows * n_per_win, n_sensors))
        for w in range(st.n_windows):
            seg = raw[w * n_per_win:(w + 1) * n_per_win, :]
            if keep[w]:
                windows.append((si, w, seg.copy()))
                block[w * n_per_win:(w + 1) * n_per_win, :] = seg
            else:
                windows.append((si, w, None))
                block[w * n_per_win:(w + 1) * n_per_win, :] = np.nan
        raw_blocks.append(block)

        # --- ground truth for this state -----------------------------------
        phys = prior.physical(theta)
        F = float(phys["F"][0]); f = float(phys["f"][0]); xf = float(phys["x_frac"][0])
        x_ice = xf * girder.L
        daf = float(dynamic_amplification(f, girder.f_n, girder.zeta))
        t_k = np.asarray(table(np.array([x_ice]))[0], dtype=float)  # µε/MN
        main = int(np.argmax(t_k))
        eps_main = PEAK_FACTOR * daf * (F / 1e6) * t_k[main]         # µε
        nominal_range = 2.0 * MPA_PER_UE * eps_main                 # MPa
        rate = float(fa.damage_rate(nominal_range, f))
        life = float(fa.remaining_life_years(rate, 0.0))
        truth.append({
            "label": st.label, "F_MN": F / 1e6, "f_Hz": f, "x_frac": xf,
            "x_ice_m": x_ice, "daf": daf,
            "transfer_uE_per_MN": [float(v) for v in t_k],
            "true_amp_uE": [float(PEAK_FACTOR * daf * (F / 1e6) * v) for v in t_k],
            "main_sensor": main,
            "nominal_stress_range_MPa": float(nominal_range),
            "damage_rate_per_s": rate,
            "remaining_life_years": life,
            "n_windows": st.n_windows, "n_kept": int(keep.sum()),
        })

    return {
        "windows": windows,
        "raw": np.vstack(raw_blocks),
        "truth": truth,
        "manifest": scenario.manifest(),
    }


# ---------------------------------------------------------------------------
# online twin on the field record + scoring
# ---------------------------------------------------------------------------


def _score_state(
    st_state: Dict[str, Any],
    truth: Dict[str, Any],
    fa: FatigueAssessment,
) -> Dict[str, Any]:
    """Score one ice state: twin posterior vs declared ground truth."""
    post = st_state["posterior"]
    F_med = float(post["F"]["median"])
    f_med = float(post["f"]["median"])
    x_med = float(post["x_frac"]["median"])
    F_true = truth["F_MN"] * 1e6
    f_true = truth["f_Hz"]
    x_true = truth["x_frac"]

    # per-gauge strain amplitude error (twin posterior predictive vs truth)
    pred_amp = [a["amp_uE_median"] for a in st_state["prediction"]["sensor_strain_amp_uE"]]
    true_amp = truth["true_amp_uE"]
    strain_err = [abs(p - t) / t for p, t in zip(pred_amp, true_amp)]

    # fatigue / life error (twin vs truth, same S-N + SCF)
    rate_med = float(st_state["fatigue"]["damage_rate_per_s"])
    life_med = float(st_state["fatigue"]["remaining_life_years"])
    rate_true = truth["damage_rate_per_s"]
    life_true = truth["remaining_life_years"]

    return {
        "label": truth["label"],
        "F_MN_median": F_med / 1e6,
        "F_MN_true": F_true / 1e6,
        "F_err": abs(F_med - F_true) / F_true,
        "f_Hz_median": f_med,
        "f_Hz_true": f_true,
        "f_err": abs(f_med - f_true) / f_true,
        "x_frac_median": x_med,
        "x_frac_true": x_true,
        "x_err": abs(x_med - x_true),
        "strain_err_max": float(max(strain_err)),
        "strain_err_mean": float(np.mean(strain_err)),
        "pred_amp_uE": [float(p) for p in pred_amp],
        "true_amp_uE": [float(t) for t in true_amp],
        "damage_rate_per_s": rate_med,
        "damage_rate_true": rate_true,
        "damage_rate_err": abs(rate_med - rate_true) / rate_true,
        "remaining_life_years": life_med,
        "remaining_life_true": life_true,
        "life_err": abs(life_med - life_true) / life_true if life_true > 0 else float("nan"),
        "advice_level": st_state["advice"]["level"],
    }


def _baseline_state(
    prior: IceLoadPrior,
    girder: HullGirder,
    table: StrainTransferTable,
    truth: Dict[str, Any],
    fa: FatigueAssessment,
) -> Dict[str, Any]:
    """The 'no twin' baseline: uncalibrated prior median, scored the same way."""
    # prior median in physical space
    samp = prior.sample(200000, np.random.default_rng(0))
    phys = prior.physical(samp)
    F_med = float(np.median(phys["F"]))
    f_med = float(np.median(phys["f"]))
    x_med = float(np.median(phys["x_frac"]))
    x_ice = x_med * girder.L
    daf = float(dynamic_amplification(f_med, girder.f_n, girder.zeta))
    t_k = np.asarray(table(np.array([x_ice]))[0], dtype=float)
    main = truth["main_sensor"]
    eps_main = PEAK_FACTOR * daf * (F_med / 1e6) * t_k[main]
    nominal_range = 2.0 * MPA_PER_UE * eps_main
    rate = float(fa.damage_rate(nominal_range, f_med))
    life = float(fa.remaining_life_years(rate, 0.0))
    pred_amp = [float(PEAK_FACTOR * daf * (F_med / 1e6) * v) for v in t_k]
    true_amp = truth["true_amp_uE"]
    strain_err = [abs(p - t) / t for p, t in zip(pred_amp, true_amp)]
    F_true = truth["F_MN"] * 1e6
    return {
        "label": truth["label"],
        "F_MN_median": F_med / 1e6,
        "F_MN_true": F_true / 1e6,
        "F_err": abs(F_med - F_true) / F_true,
        "f_Hz_median": f_med,
        "f_Hz_true": truth["f_Hz"],
        "f_err": abs(f_med - truth["f_Hz"]) / truth["f_Hz"],
        "x_frac_median": x_med,
        "x_frac_true": truth["x_frac"],
        "x_err": abs(x_med - truth["x_frac"]),
        "strain_err_max": float(max(strain_err)),
        "strain_err_mean": float(np.mean(strain_err)),
        "pred_amp_uE": pred_amp,
        "true_amp_uE": [float(t) for t in true_amp],
        "damage_rate_per_s": rate,
        "damage_rate_true": truth["damage_rate_per_s"],
        "damage_rate_err": abs(rate - truth["damage_rate_per_s"]) / truth["damage_rate_per_s"],
        "remaining_life_years": life,
        "remaining_life_true": truth["remaining_life_years"],
        "life_err": abs(life - truth["remaining_life_years"]) / truth["remaining_life_years"]
                    if truth["remaining_life_years"] > 0 else float("nan"),
        "advice_level": "n/a",
    }


def run_field_validation(
    scenario: Optional[FieldScenario] = None,
    girder: Optional[HullGirder] = None,
    prior: Optional[IceLoadPrior] = None,
    config: Optional[TwinConfig] = None,
) -> Dict[str, Any]:
    """Run the online twin on a field-like record and score it.

    Returns a JSON-serializable dict with the per-state twin scores, the
    per-state baseline scores, the aggregate metrics, and the acceptance
    verdicts.
    """
    scenario = scenario or default_field_scenario()
    girder = girder or HullGirder()
    prior = prior or IceLoadPrior()
    cfg = TwinConfig(
        n_particles=scenario.n_particles,
        process_noise=tuple(scenario.process_noise),
        sensor_noise_uE=scenario.sensor_noise_uE,
        seed=scenario.seed,
    )
    if config is not None:
        cfg = config
    table = StrainTransferTable(
        girder, x_frac_min=prior.x_frac_min, x_frac_max=prior.x_frac_max, l_ice=cfg.l_ice)
    fa = FatigueAssessment(scf_hotspot=cfg.scf_hotspot)

    record = generate_field_record(scenario, girder, prior, table)
    truth = record["truth"]

    # --- run the online twin ------------------------------------------------
    twin = IceLoadDigitalTwin(girder=girder, prior=prior, config=cfg)
    history: List[Dict[str, Any]] = []
    state_end: Dict[int, Dict[str, Any]] = {}
    n_dropped = 0
    for (si, w, raw_win) in record["windows"]:
        if raw_win is None:
            n_dropped += 1
            continue
        st = twin.update(raw_win, scenario.dt)
        post = st["posterior"]
        history.append({
            "state": si, "win": w,
            "F_MN": float(post["F"]["median"]) / 1e6,
            "f_Hz": float(post["f"]["median"]),
            "x_frac": float(post["x_frac"]["median"]),
            "F_std_MN": float(post["F"]["std"]) / 1e6,
            "ess": float(st["observation"]["ess"]),
            "step_ms": float(st["observation"]["step_seconds"]) * 1e3,
        })
        state_end[si] = st  # keep the last (converged) state of each segment

    # --- score each state (twin vs baseline) --------------------------------
    per_state_twin = []
    per_state_base = []
    for si, tr in enumerate(truth):
        per_state_twin.append(_score_state(state_end[si], tr, fa))
        per_state_base.append(_baseline_state(prior, girder, table, tr, fa))

    # --- aggregate ----------------------------------------------------------
    def _agg(rows, key):
        return float(np.mean([r[key] for r in rows]))

    agg_twin = {
        "F_err_mean": _agg(per_state_twin, "F_err"),
        "F_err_max": float(max(r["F_err"] for r in per_state_twin)),
        "f_err_mean": _agg(per_state_twin, "f_err"),
        "x_err_mean": _agg(per_state_twin, "x_err"),
        "strain_err_max": float(max(r["strain_err_max"] for r in per_state_twin)),
        "damage_rate_err_mean": _agg(per_state_twin, "damage_rate_err"),
        "life_err_mean": _agg(per_state_twin, "life_err"),
    }
    agg_base = {
        "F_err_mean": _agg(per_state_base, "F_err"),
        "F_err_max": float(max(r["F_err"] for r in per_state_base)),
        "f_err_mean": _agg(per_state_base, "f_err"),
        "x_err_mean": _agg(per_state_base, "x_err"),
        "strain_err_max": float(max(r["strain_err_max"] for r in per_state_base)),
        "damage_rate_err_mean": _agg(per_state_base, "damage_rate_err"),
        "life_err_mean": _agg(per_state_base, "life_err"),
    }

    # --- acceptance criteria (machine-decidable) ----------------------------
    a_ok = bool(all(r["F_err"] < 0.10 for r in per_state_twin))
    crit = {
        # (a) per-state end-to-end ice force error < 10% (all states)
        "a_F_err_all_lt_10pct": a_ok,
        # (b) per-state max-gauge strain error < 10% (all states)
        "b_strain_err_all_lt_10pct": bool(all(r["strain_err_max"] < 0.10 for r in per_state_twin)),
        # (c) damage-rate error < 25% (mean over states)
        "c_damage_rate_err_lt_25pct": bool(agg_twin["damage_rate_err_mean"] < 0.25),
        # (d) remaining-life error < 25% (mean over states)
        "d_life_err_lt_25pct": bool(agg_twin["life_err_mean"] < 0.25),
        # (e) twin beats the uncalibrated baseline on mean F error
        "e_twin_beats_baseline": bool(agg_twin["F_err_mean"] < agg_base["F_err_mean"]),
        # (f) dropout robustness: the record includes dropouts and (a) still holds
        "f_dropout_robust": bool(n_dropped > 0 and a_ok),
    }
    crit["n_dropped_windows"] = int(n_dropped)
    crit["n_windows_total"] = int(len(record["windows"]))

    step_ms = [h["step_ms"] for h in history]
    return {
        "manifest": record["manifest"],
        "n_dropped_windows": int(n_dropped),
        "n_windows_total": int(len(record["windows"])),
        "per_state_twin": per_state_twin,
        "per_state_baseline": per_state_base,
        "aggregate_twin": agg_twin,
        "aggregate_baseline": agg_base,
        "criteria": crit,
        "timing": {
            "n_steps": int(len(history)),
            "step_ms_mean": float(np.mean(step_ms)) if step_ms else 0.0,
            "step_ms_max": float(np.max(step_ms)) if step_ms else 0.0,
        },
        "history": history,
        "truth": truth,
    }
