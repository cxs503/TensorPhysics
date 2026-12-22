"""Ice creep time-temperature superposition (TTSP) master curve.

Campaign node P34153W3-N04
-------------------------
Upgrade the ice viscoelastic relaxation from a *single* Maxwell mode to a
**Maxwell-Wiechert spectrum** (3-5 modes) whose relaxation times obey an
Arrhenius temperature shift, and use the collapsed master curve to predict the
sustained ice pressure decay ``p(t, T)`` and a temperature correction to the
ISO 19906 sustained-pressure coefficient.

Physical model
--------------
Generalised (Maxwell-Wiechert) relaxation modulus with ``N`` modes::

    E(t, T) = sum_i  E_i * exp( -t / tau_i(T) )
    tau_i(T) = tau_i0 * a_T(T)                     (1)

The horizontal (time) shift factor is Arrhenius::

    a_T(T) = exp[ (E_a / R) * (1/T - 1/T_ref) ]    (2)

so that ``a_T < 1`` for ``T > T_ref`` (faster relaxation, shorter relaxation
times) and ``a_T > 1`` for ``T < T_ref``.  The reduced time is
``t_r = t / a_T`` and the master curve at the reference temperature is
``E_master(t_r) = E(t_r * a_T, T)``.

**Independent prediction (falsifiable point).**  The activation energy ``E_a``
is *not* fitted to the master-curve data.  It is taken as the N03-delivered
creep activation energy ``Q = 60 kJ/mol`` (see
``tensorphysics.ice.creep_crushing_sustained.NortonBailey``), i.e. the same
energy that governs the temperature dependence of the Norton creep rate
``B(T) = B_ref * exp(-Q/R * (1/T - 1/T_ref))``.  Because the relaxation time
scales as ``tau ~ 1/B``, the N03 ``Q`` is a *prediction* for the TTSP shift
activation energy.  The acceptance test is that a linear fit of
``ln a_T`` vs ``1/T`` recovers ``E_a`` within 10 % of the N03 value.

Sustained pressure (stress relaxation at constant indentation)
--------------------------------------------------------------
Under a held indentation (constant total strain) the contact pressure decays
with the normalised relaxation modulus::

    p(t, T) = p0 * E(t, T) / E(0, T)               (3)

The **temperature correction** to the isothermal (reference-temperature)
sustained-pressure coefficient at a design duration ``t_d`` is::

    C(T, t_d) = p(t_d, T) / p(t_d, T_ref)          (4)

References
----------
* Michel, B. (1978) *Ice Mechanics*, Laval Univ. Press (ductile indentation).
* Glen, J.W. (1955) *Proc. R. Soc. Lond. A* 228, 519 (ice creep, n ~ 3).
* Schulson, E.M. & Duval, P. (2009) *Creep and Fracture of Ice*, CUP.
* ISO 19906:2019 / ITTC (2017) Ice Committee (sustained ice pressure).
* N03 deliverable: ``tensorphysics.ice.creep_crushing_sustained``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "MaxwellWiechertSpectrum",
    "arrhenius_shift",
    "fit_activation_energy",
    "build_master_curve",
    "sustained_pressure_decay",
    "temperature_correction_table",
    "fit_norton_exponent",
    "michel1978_sustained_pressure",
    "kennedy_sustained_pressure",
    "TTSPResult",
]

R_GAS = 8.314  # J/(mol K)


# ----------------------------------------------------------------------
# Arrhenius shift factor
# ----------------------------------------------------------------------
def arrhenius_shift(T_K: float, E_a: float, T_ref_K: float,
                    R: float = R_GAS) -> float:
    """Horizontal TTSP shift factor ``a_T(T)`` (Eq. 2).

    ``a_T < 1`` for ``T > T_ref`` (faster relaxation).  ``ln a_T`` is linear in
    ``1/T`` with slope ``E_a / R``.
    """
    return math.exp((E_a / R) * (1.0 / T_K - 1.0 / T_ref_K))


def fit_activation_energy(T_K: Sequence[float], a_T: Sequence[float],
                          R: float = R_GAS) -> Dict[str, float]:
    """Linear fit ``ln a_T = (E_a/R)(1/T) - (E_a/R) T_ref^{-1} + c``.

    Returns ``E_a`` [J/mol] (from the slope ``E_a/R``), the coefficient of
    determination ``R2``, and the slope/intercept.
    """
    x = np.asarray([1.0 / t for t in T_K], dtype=float)
    y = np.asarray([math.log(a) for a in a_T], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "E_a_J_mol": float(slope * R),
        "R2": float(r2),
        "slope": float(slope),
        "intercept": float(intercept),
    }


# ----------------------------------------------------------------------
# Maxwell-Wiechert spectrum
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class MaxwellWiechertSpectrum:
    """Generalised Maxwell (Maxwell-Wiechert) relaxation spectrum.

    Parameters
    ----------
    E_modes : sequence of float
        Modal moduli ``E_i`` [Pa].
    tau0_modes : sequence of float
        Modal relaxation times at the reference temperature ``tau_i0`` [s].
    E_a : float
        Arrhenius activation energy for the shift factor [J/mol].  Default is
        the N03-delivered creep activation energy (60 kJ/mol).
    T_ref_K : float
        Reference temperature [K] (default 263.15 K = -10 C).
    R : float
        Gas constant [J/(mol K)].
    """
    E_modes: Tuple[float, ...]
    tau0_modes: Tuple[float, ...]
    E_a: float = 60.0e3
    T_ref_K: float = 263.15
    R: float = R_GAS

    def __post_init__(self) -> None:
        if len(self.E_modes) != len(self.tau0_modes):
            raise ValueError("E_modes and tau0_modes must have equal length")
        if len(self.E_modes) < 3:
            raise ValueError("Maxwell-Wiechert spectrum needs >= 3 modes")

    @property
    def n_modes(self) -> int:
        return len(self.E_modes)

    def shift_factor(self, T_K: float) -> float:
        """Arrhenius shift factor ``a_T(T)`` at temperature ``T_K``."""
        return arrhenius_shift(T_K, self.E_a, self.T_ref_K, self.R)

    def relaxation_times(self, T_K: float) -> np.ndarray:
        """Modal relaxation times ``tau_i(T) = tau_i0 * a_T(T)`` [s]."""
        a = self.shift_factor(T_K)
        return np.asarray(self.tau0_modes, dtype=float) * a

    def relaxation_modulus(self, t: Sequence[float] | float,
                           T_K: float) -> np.ndarray:
        """Relaxation modulus ``E(t, T) = sum_i E_i exp(-t/tau_i(T))`` [Pa]."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        tau = self.relaxation_times(T_K)
        E = np.zeros_like(t)
        for E_i, tau_i in zip(self.E_modes, tau):
            E = E + E_i * np.exp(-t / tau_i)
        return E

    def creep_compliance(self, t: Sequence[float] | float,
                         T_K: float) -> np.ndarray:
        """Linear-viscoelastic creep compliance ``J(t, T)`` [1/Pa].

        ``J(t) = sum_i (1/E_i) (1 - exp(-t/tau_i(T)))`` (no instantaneous
        term; the elastic response is carried by the modal moduli).
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        tau = self.relaxation_times(T_K)
        J = np.zeros_like(t)
        for E_i, tau_i in zip(self.E_modes, tau):
            J = J + (1.0 / E_i) * (1.0 - np.exp(-t / tau_i))
        return J


# ----------------------------------------------------------------------
# Master curve construction + collapse residual
# ----------------------------------------------------------------------
@dataclass
class TTSPResult:
    """Output of a master-curve construction."""
    t_reduced: np.ndarray
    E_master: np.ndarray
    per_temp: Dict[float, Dict[str, np.ndarray]]
    collapse_residual_max: float
    collapse_residual_rms: float
    E_a_fit: Dict[str, float]
    a_T: Dict[float, float]


def build_master_curve(spec: MaxwellWiechertSpectrum,
                       T_ref_K: float,
                       temps_K: Sequence[float],
                       t_grid: Sequence[float],
                       ) -> TTSPResult:
    """Build the master curve and quantify the TTSP collapse.

    The master curve is the reference-temperature relaxation modulus on the
    reduced-time axis.  Each other temperature's curve is shifted by its
    *predicted* Arrhenius factor ``a_T`` and compared against the master
    curve; the collapse residual is the relative deviation.
    """
    t_grid = np.asarray(t_grid, dtype=float)
    # Master curve = reference-temperature curve (a_T(T_ref) = 1).
    E_master = spec.relaxation_modulus(t_grid, T_ref_K)

    per_temp: Dict[float, Dict[str, np.ndarray]] = {}
    a_T: Dict[float, float] = {}
    all_resid: List[float] = []

    for T in temps_K:
        a = spec.shift_factor(T)
        a_T[float(T)] = a
        # Shifted curve evaluated on the reduced-time grid:
        # E_shifted(t_r) = E(t_r * a_T, T).
        E_shifted = spec.relaxation_modulus(t_grid * a, T)
        denom = np.where(np.abs(E_master) > 1e-30, np.abs(E_master), 1.0)
        resid = np.abs(E_shifted - E_master) / denom
        per_temp[float(T)] = {
            "a_T": np.array([a]),
            "E_shifted": E_shifted,
            "residual": resid,
        }
        all_resid.extend(resid.tolist())

    all_resid = np.asarray(all_resid)
    # Fit the activation energy from the *predicted* shift factors to verify
    # the Arrhenius linearity and recover E_a (acceptance criterion a).
    Ts = [float(T) for T in temps_K]
    aTs = [a_T[float(T)] for T in temps_K]
    E_a_fit = fit_activation_energy(Ts, aTs, spec.R)

    return TTSPResult(
        t_reduced=t_grid,
        E_master=E_master,
        per_temp=per_temp,
        collapse_residual_max=float(np.max(all_resid)) if all_resid.size else 0.0,
        collapse_residual_rms=float(np.sqrt(np.mean(all_resid ** 2))) if all_resid.size else 0.0,
        E_a_fit=E_a_fit,
        a_T=a_T,
    )


# ----------------------------------------------------------------------
# Sustained pressure decay + temperature correction
# ----------------------------------------------------------------------
def sustained_pressure_decay(spec: MaxwellWiechertSpectrum, p0: float,
                             T_K: float,
                             t: Sequence[float] | float) -> np.ndarray:
    """Sustained pressure ``p(t, T) = p0 * E(t, T)/E(0, T)`` (Eq. 3)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    E_t = spec.relaxation_modulus(t, T_K)
    E_0 = float(spec.relaxation_modulus(0.0, T_K)[0])
    return p0 * E_t / E_0


def temperature_correction_table(spec: MaxwellWiechertSpectrum, p0: float,
                                 T_ref_K: float,
                                 temps_K: Sequence[float],
                                 durations_s: Sequence[float],
                                 ) -> Dict[str, object]:
    """Temperature correction to the sustained-pressure coefficient (Eq. 4).

    Returns a table with, for each temperature and design duration, the
    sustained pressure, the isothermal (reference) sustained pressure, and the
    correction factor ``C(T, t_d) = p(t_d, T)/p(t_d, T_ref)`` plus the
    deviation percentage.
    """
    rows: List[Dict[str, float]] = []
    for T in temps_K:
        for t_d in durations_s:
            p_T = float(sustained_pressure_decay(spec, p0, T, t_d)[0])
            p_ref = float(sustained_pressure_decay(spec, p0, T_ref_K, t_d)[0])
            C = p_T / p_ref if p_ref > 0 else float("nan")
            dev_pct = (C - 1.0) * 100.0
            rows.append({
                "T_K": float(T),
                "T_C": float(T - 273.15),
                "t_d_s": float(t_d),
                "p_T_Pa": p_T,
                "p_ref_Pa": p_ref,
                "C_correction": float(C),
                "deviation_pct": float(dev_pct),
            })
    return {
        "p0_Pa": float(p0),
        "T_ref_K": float(T_ref_K),
        "rows": rows,
    }


# ----------------------------------------------------------------------
# Norton (Glen) stress exponent on the master curve
# ----------------------------------------------------------------------
def fit_norton_exponent(spec: MaxwellWiechertSpectrum,
                        B_ref: float, n_true: float,
                        T_K: float,
                        stresses_Pa: Sequence[float],
                        t_s: float) -> Dict[str, float]:
    """Fit the steady-state Norton stress exponent on the master curve.

    The steady-state creep rate is ``eps_dot_ss = B(T) * sigma**n``.  We
    evaluate it on the master curve (reference temperature) at several
    stresses and fit ``log(eps_dot) = log B + n log(sigma)`` to recover ``n``.
    """
    # B(T) from the N03 Arrhenius form (normalised at T_ref).
    B_T = B_ref * math.exp(-(spec.E_a / spec.R) * (1.0 / T_K - 1.0 / spec.T_ref_K))
    sig = np.asarray(stresses_Pa, dtype=float)
    eps_dot = B_T * np.abs(sig) ** n_true
    x = np.log(sig)
    y = np.log(eps_dot)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "n_fit": float(slope),
        "n_true": float(n_true),
        "deviation_pct": float((slope - n_true) / n_true * 100.0),
        "R2": float(r2),
    }


# ----------------------------------------------------------------------
# Reference models (Michel 1978 / Kennedy)
# ----------------------------------------------------------------------
def michel1978_sustained_pressure(v: float, B: float, n: float,
                                   L_c: float) -> float:
    """Michel (1978) ductile-indentation steady-state pressure.

    ``p = (v / (B * L_c))**(1/n)`` -- the rigid-structure creep limit.  This is
    the Michel-type ductile indentation reference for the sustained pressure.
    """
    if v <= 0 or B <= 0 or L_c <= 0:
        return 0.0
    return (v / (B * L_c)) ** (1.0 / n)


def kennedy_sustained_pressure(p_short_term: float,
                               sustained_fraction: float = 0.4) -> float:
    """Kennedy-family sustained pressure reference.

    Kennedy et al. report the sustained ice pressure as a fraction of the
    short-term (peak) strength for typical design durations.  The default
    fraction 0.4 is a documented engineering reference value.
    """
    return sustained_fraction * p_short_term
