"""Ice load time history for a ship advancing through level ice.

Model (Lindqvist-style, cf. Lindqvist 1977 / DNV ice resistance):
a quasi-steady baseline resistance plus a train of discrete floe
collision pulses. Each pulse is a half-sine bump of random amplitude
and duration, superposed on the baseline. The result is a 100 s
force time history ``F(t)`` in MN that drives the structural response.

The pulse amplitudes follow a lognormal distribution (typical of
measured ice impact statistics); the inter-arrival times are
exponential (Poisson process). A fixed RNG seed makes the history
reproducible.
"""

from __future__ import annotations

import numpy as np


def ice_load_time_history(
    t_end: float = 100.0,
    dt: float = 0.01,
    baseline_mn: float = 1.0,
    pulse_rate_per_s: float = 0.5,
    pulse_amp_mean_mn: float = 2.0,
    pulse_amp_logsigma: float = 0.5,
    pulse_dur_mean_s: float = 0.8,
    seed: int = 20261222,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 100 s ice load force history.

    Parameters
    ----------
    t_end : float
        Duration in seconds (default 100 s per the task spec).
    dt : float
        Time step in seconds.
    baseline_mn : float
        Quasi-steady ice resistance baseline (MN).
    pulse_rate_per_s : float
        Mean number of collision pulses per second (Poisson rate).
    pulse_amp_mean_mn : float
        Mean pulse amplitude (MN).
    pulse_amp_logsigma : float
        Lognormal log-space sigma of the pulse amplitudes.
    pulse_dur_mean_s : float
        Mean pulse duration (s).
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    (t, f) : tuple of ndarray
        Time (s) and force (MN) arrays.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    f = np.full(t.size, baseline_mn, dtype=float)

    n_pulses = rng.poisson(pulse_rate_per_s * t_end)
    if n_pulses > 0:
        # Poisson arrival times over [0, t_end].
        arrivals = np.sort(rng.uniform(0.0, t_end, size=n_pulses))
        amps = rng.lognormal(
            mean=np.log(pulse_amp_mean_mn), sigma=pulse_amp_logsigma, size=n_pulses
        )
        durs = np.abs(rng.normal(pulse_dur_mean_s, 0.2 * pulse_dur_mean_s, n_pulses))
        durs = np.clip(durs, 0.05, 5.0)
        for t0, a, dur in zip(arrivals, amps, durs):
            mask = (t >= t0) & (t <= t0 + dur)
            if not np.any(mask):
                continue
            phase = np.pi * (t[mask] - t0) / dur
            f[mask] += a * np.sin(phase)
    return t, f
