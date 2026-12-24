"""Cabin noise propagation chain: structure vibration → TL → SPL × SEA.

Public API:

* :class:`~tensorphysics.cabin_noise_propagation.chain.CabinNoiseCase` — input set.
* :func:`~tensorphysics.cabin_noise_propagation.chain.run_cabin_noise_chain` — the chain.
* :mod:`~tensorphysics.cabin_noise_propagation.vibration` — velocity spectrum models.
* :mod:`~tensorphysics.cabin_noise_propagation.transmission_loss` — TL models.
* :mod:`~tensorphysics.cabin_noise_propagation.sea` — SEA energy balance.
* :mod:`~tensorphysics.cabin_noise_propagation.spl` — SPL computation.
* :mod:`~tensorphysics.cabin_noise_propagation.bands` — 1/3-octave band algebra.

Acceptance criteria (machine-evaluable):

* **C1 mass law** — single-leaf TL vs ``20·log₁₀(f·m) - 47`` error ≤ 2 dB.
* **C2 critical frequency** — TL dip at ``f_c`` within 10%.
* **C3 SEA energy balance** — input = dissipated + coupled, residual ≤ 5%.
* **C4 SPL vs analytical** — SPL vs room mode summation error ≤ 3 dB.
* **C5 frequency trend** — low-f by modes, high-f by SEA.
* **C6 degradation** — ``TL → ∞`` gives ``SPL → background``.
* **C7 dimensional consistency** — TL in dB, SPL in dB re 20 μPa, E in J.
"""

from .bands import (
    G,
    OneThirdOctaveBands,
    one_third_octave_bands,
    band_mean_square,
    bands_sum_square,
    rms_from_mean_square,
    db_from_level,
    bands_over_range,
)
from .chain import (
    CabinNoiseCase,
    run_cabin_noise_chain,
    validate_mass_law,
    validate_critical_frequency,
    validate_sea_energy_balance,
    validate_spl_analytical,
    validate_frequency_trend,
    validate_degradation,
    validate_dimensional_consistency,
)
from .sea import (
    SeaSubsystem,
    SeaSystem,
    two_subsystem_sea,
    spl_from_energy,
    energy_from_spl,
    coupling_loss_factor,
    internal_loss_factor,
    P_REF_PA,
    C_AIR,
    RHO_AIR,
)
from .spl import (
    SPLComputer,
    spl_from_sea_energy,
    spl_from_transmitted_power,
    spl_from_panel_velocity,
    room_mode_spl,
    sound_power_level,
    sound_pressure_level,
)
from .transmission_loss import (
    SingleLeafTL,
    DoubleLeafTL,
    mass_law_tl,
    critical_frequency,
    single_leaf_tl,
    double_leaf_tl,
    cavity_resonance_frequency,
)
from .vibration import (
    VibrationSpectrum,
    synthetic_machinery_spectrum,
    rms_velocity_from_spectrum,
    velocity_spectrum_to_bands,
    velocity_rms_from_bands,
    velocity_db_from_bands,
)

__all__ = [
    # Bands
    "G",
    "OneThirdOctaveBands",
    "one_third_octave_bands",
    "band_mean_square",
    "bands_sum_square",
    "rms_from_mean_square",
    "db_from_level",
    "bands_over_range",
    # Chain
    "CabinNoiseCase",
    "run_cabin_noise_chain",
    "validate_mass_law",
    "validate_critical_frequency",
    "validate_sea_energy_balance",
    "validate_spl_analytical",
    "validate_frequency_trend",
    "validate_degradation",
    "validate_dimensional_consistency",
    # SEA
    "SeaSubsystem",
    "SeaSystem",
    "two_subsystem_sea",
    "spl_from_energy",
    "energy_from_spl",
    "coupling_loss_factor",
    "internal_loss_factor",
    "P_REF_PA",
    "C_AIR",
    "RHO_AIR",
    # SPL
    "SPLComputer",
    "spl_from_sea_energy",
    "spl_from_transmitted_power",
    "spl_from_panel_velocity",
    "room_mode_spl",
    "sound_power_level",
    "sound_pressure_level",
    # Transmission loss
    "SingleLeafTL",
    "DoubleLeafTL",
    "mass_law_tl",
    "critical_frequency",
    "single_leaf_tl",
    "double_leaf_tl",
    "cavity_resonance_frequency",
    # Vibration
    "VibrationSpectrum",
    "synthetic_machinery_spectrum",
    "rms_velocity_from_spectrum",
    "velocity_spectrum_to_bands",
    "velocity_rms_from_bands",
    "velocity_db_from_bands",
]
