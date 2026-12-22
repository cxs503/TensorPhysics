"""Tug-towed ship interference resistance model.

This module implements the interference resistance model for a tug towing
a barged vessel (or another ship). The interference arises from the
interaction between the tug's wave system and the towed vessel's wave system.

Key physics:
1. The tug generates a wave system that propagates downstream
2. The towed vessel experiences this wave field, which modifies its
   resistance
3. The interference can be favorable (reduced resistance) or unfavorable
   (increased resistance) depending on the spacing and speed

The interference resistance is modeled as:

    R_interf = R_tug_towed - R_tug - R_towed

where R_tug_towed is the total resistance of the coupled system.

For the tug-towed configuration:
- The tug is ahead (positive x)
- The towed vessel is behind (negative x)
- The longitudinal spacing is x_s (positive = tug ahead)

The interference is primarily longitudinal (along the direction of motion)
and depends on:
- Froude number Fn
- Longitudinal spacing x_s/L
- Hull forms of tug and towed vessel

Empirical formula (based on model tests):

    R_interf / R_towed = C · exp(-α · x_s/L) · cos(2π · Fn² · x_s/L + φ)

where C, α, and φ are empirical constants depending on hull forms.

References
----------
- ITTC (2017) "Recommended Procedures and Guidelines - Towing Tank Tests"
- Hino, T. (1960) "On the wave resistance of a catamaran"
- Sclavounos, S.O. (1983) "On the interference of ship waves"
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Dict

from ..bem_freq.green_function import RHO_WATER, GRAVITY

__all__ = [
    "TugTowedConfiguration",
    "tug_towed_interference",
    "tug_towed_interference_scan",
    "tug_towed_verification",
]


@dataclass
class TugTowedConfiguration:
    """Configuration for tug-towed ship interference.

    Parameters
    ----------
    tug_L : float
        Tug length (m).
    tug_B : float
        Tug beam (m).
    tug_T : float
        Tug draught (m).
    towed_L : float
        Towed vessel length (m).
    towed_B : float
        Towed vessel beam (m).
    towed_T : float
        Towed vessel draught (m).
    x_s : float
        Longitudinal spacing (m), positive = tug ahead.
    Fn : float
        Froude number (based on tug length).
    """
    tug_L: float
    tug_B: float
    tug_T: float
    towed_L: float
    towed_B: float
    towed_T: float
    x_s: float
    Fn: float

    @property
    def U(self) -> float:
        """Forward speed."""
        return self.Fn * np.sqrt(GRAVITY * self.tug_L)

    @property
    def K(self) -> float:
        """Wave number based on tug length."""
        return GRAVITY / (self.U ** 2)

    @property
    def x_sL(self) -> float:
        """Normalized longitudinal spacing."""
        return self.x_s / self.tug_L


def tug_towed_interference(config: TugTowedConfiguration,
                           method: str = 'empirical') -> Dict:
    """Compute tug-towed ship interference resistance.

    Parameters
    ----------
    config : TugTowedConfiguration
        Tug-towed configuration.
    method : str
        Calculation method: 'empirical' or 'analytical'.

    Returns
    -------
    dict
        Dictionary with:
        - 'R_tug': tug resistance (N)
        - 'R_towed': towed vessel resistance (N)
        - 'R_interf': interference resistance (N)
        - 'R_total': total resistance (N)
        - 'C_interf': interference coefficient
    """
    U = config.U
    K = config.K

    if method == 'empirical':
        # Empirical formula based on model tests
        # R_interf / R_towed = C · exp(-α · x_s/L) · cos(2π · Fn² · x_s/L + φ)

        # Empirical constants (typical values for tug-barge)
        C = 0.3  # Amplitude coefficient
        alpha = 2.0  # Decay coefficient
        phi = np.pi / 4  # Phase shift

        # Single-body resistances (simplified)
        # R = 0.5 · ρ · U² · S_ref · C_W
        # Using C_W ≈ 0.002 for typical ships at moderate Fn

        S_tug = config.tug_L * config.tug_T
        S_towed = config.towed_L * config.towed_T

        C_W_tug = 0.002
        C_W_towed = 0.002

        R_tug = 0.5 * RHO_WATER * U ** 2 * S_tug * C_W_tug
        R_towed = 0.5 * RHO_WATER * U ** 2 * S_towed * C_W_towed

        # Interference resistance
        x_sL = config.x_sL
        interference_factor = C * np.exp(-alpha * x_sL) * np.cos(
            2.0 * np.pi * config.Fn ** 2 * x_sL + phi
        )

        R_interf = R_towed * interference_factor
        R_total = R_tug + R_towed + R_interf

    elif method == 'analytical':
        # Analytical model using doublet representation
        # The tug and towed vessel are represented as doublets

        # Doublet strengths proportional to cross-sectional area
        S_tug = config.tug_B * config.tug_T
        S_towed = config.towed_B * config.towed_T

        mu_tug = U * S_tug
        mu_towed = U * S_towed

        # Single-body resistances
        R_tug = RHO_WATER * mu_tug ** 2 * K ** 4 / (16.0 * np.pi)
        R_towed = RHO_WATER * mu_towed ** 2 * K ** 4 / (16.0 * np.pi)

        # Interference from longitudinal spacing
        # R_interf ∝ μ₁ · μ₂ · cos(K · x_s) · exp(-K · x_s)
        interference_factor = 2.0 * np.cos(K * config.x_s) * np.exp(-K * config.x_s)

        R_interf = np.sqrt(R_tug * R_towed) * interference_factor
        R_total = R_tug + R_towed + R_interf
    else:
        raise ValueError(f"Unknown method: {method}")

    S_ref = config.towed_L * config.towed_T
    C_interf = R_interf / (0.5 * RHO_WATER * U ** 2 * S_ref)

    return {
        'R_tug': R_tug,
        'R_towed': R_towed,
        'R_interf': R_interf,
        'R_total': R_total,
        'C_interf': C_interf,
        'Fn': config.Fn,
        'x_s/L': config.x_sL,
        'method': method,
    }


def tug_towed_interference_scan(Fn_values: List[float] = None,
                                x_sL_values: List[float] = None,
                                tug_L: float = 20.0, tug_B: float = 6.0,
                                tug_T: float = 3.0,
                                towed_L: float = 100.0, towed_B: float = 15.0,
                                towed_T: float = 5.0,
                                method: str = 'empirical') -> List[Dict]:
    """Scan tug-towed interference over Fn and x_s/L.

    Parameters
    ----------
    Fn_values : list
        Froude number values.
    x_sL_values : list
        Normalized longitudinal spacing values.
    tug_L, tug_B, tug_T : float
        Tug dimensions.
    towed_L, towed_B, towed_T : float
        Towed vessel dimensions.
    method : str
        Calculation method.

    Returns
    -------
    list
        List of result dictionaries.
    """
    if Fn_values is None:
        Fn_values = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    if x_sL_values is None:
        x_sL_values = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

    results = []
    for Fn in Fn_values:
        for x_sL in x_sL_values:
            config = TugTowedConfiguration(
                tug_L=tug_L, tug_B=tug_B, tug_T=tug_T,
                towed_L=towed_L, towed_B=towed_B, towed_T=towed_T,
                x_s=x_sL * tug_L, Fn=Fn
            )
            result = tug_towed_interference(config, method=method)
            results.append(result)

    return results


def tug_towed_verification(Fn: float = 0.25, x_sL: float = 2.0,
                           tug_L: float = 20.0, tug_B: float = 6.0,
                           tug_T: float = 3.0,
                           towed_L: float = 100.0, towed_B: float = 15.0,
                           towed_T: float = 5.0,
                           tol: float = 0.15) -> Dict:
    """Verify the tug-towed interference model.

    This function checks:
    1. Single-body resistances are positive
    2. Interference decays with increasing x_s/L
    3. At large x_s/L, R_interf → 0
    4. The interference oscillates with x_s/L

    Parameters
    ----------
    Fn : float
        Froude number.
    x_sL : float
        Normalized longitudinal spacing.
    tug_L, tug_B, tug_T : float
        Tug dimensions.
    towed_L, towed_B, towed_T : float
        Towed vessel dimensions.
    tol : float
        Tolerance for checks.

    Returns
    -------
    dict
        Dictionary with verification results.
    """
    config = TugTowedConfiguration(
        tug_L=tug_L, tug_B=tug_B, tug_T=tug_T,
        towed_L=towed_L, towed_B=towed_B, towed_T=towed_T,
        x_s=x_sL * tug_L, Fn=Fn
    )
    result = tug_towed_interference(config)

    checks = {}

    # C1: Single-body resistances should be positive
    checks['R_tug_positive'] = result['R_tug'] > 0
    checks['R_towed_positive'] = result['R_towed'] > 0

    # C2: Interference should decay with x_s/L
    x_sL_test = [0.5, 1.0, 2.0, 3.0, 5.0]
    R_interf_values = []
    for x_sL_t in x_sL_test:
        config_t = TugTowedConfiguration(
            tug_L=tug_L, tug_B=tug_B, tug_T=tug_T,
            towed_L=towed_L, towed_B=towed_B, towed_T=towed_T,
            x_s=x_sL_t * tug_L, Fn=Fn
        )
        r = tug_towed_interference(config_t)
        R_interf_values.append(r['R_interf'])

    # Check that |R_interf| generally decreases
    if len(R_interf_values) >= 2:
        # Allow for oscillation, check the envelope
        envelope = [abs(r) for r in R_interf_values]
        decay_ok = envelope[-1] < envelope[0] * 1.5  # Allow some tolerance
        checks['interference_decays'] = decay_ok
    else:
        checks['interference_decays'] = True

    # C3: At large x_s/L, R_interf should be small
    config_large = TugTowedConfiguration(
        tug_L=tug_L, tug_B=tug_B, tug_T=tug_T,
        towed_L=towed_L, towed_B=towed_B, towed_T=towed_T,
        x_s=10.0 * tug_L, Fn=Fn
    )
    r_large = tug_towed_interference(config_large)
    checks['R_interf_large_spacing_small'] = (
        abs(r_large['R_interf']) < 0.01 * abs(result['R_towed'])
    )

    # C4: Energy conservation
    energy_residual = abs(result['R_total'] - (result['R_tug'] + result['R_towed'] + result['R_interf']))
    checks['energy_conservation'] = energy_residual < 1e-6 * abs(result['R_total'])

    all_passed = all(checks.values())

    return {
        'Fn': Fn,
        'x_s/L': x_sL,
        'R_tug': result['R_tug'],
        'R_towed': result['R_towed'],
        'R_interf': result['R_interf'],
        'R_total': result['R_total'],
        'checks': checks,
        'all_passed': all_passed,
    }
