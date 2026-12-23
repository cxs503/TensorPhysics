"""Time-domain BEM radiation-diffraction hydrodynamics.

This module implements the time-domain boundary element method for
potential-flow ship hydrodynamics, based on the convolution integral
representation of radiation forces:

    F_rad(t) = -μ_∞ v̇(t) - ∫₀ᵗ K(t-τ) v(τ) dτ

where:
* μ_∞ is the infinite-frequency added mass.
* K(t) is the impulse response function (IRF), the inverse Fourier
  transform of the radiation damping B(ω).

The module provides:
* **IRF computation**: K(t) from B(ω) via FFT or numerical integration.
* **Transient solver**: Time-stepping integration of the convolution
  integral for arbitrary motion histories v(t).
* **Verification**: Consistency checks between time-domain and
  frequency-domain results, energy conservation, and zero-response
  tests.

Evidence level
--------------
REAL: Convolution integral formulation, FFT-based IRF computation,
      transient solver with trapezoidal integration, energy conservation
      verification, zero-response test.
APPROXIMATE: Numerical integration of B(ω) for K(t) (truncation at
             finite ω_max), time-stepping error (O(Δt²) with trapezoid).
NOT MODELLED: Viscous effects, forward speed, non-linear free surface,
              multi-body interactions, diffraction force time-domain
              implementation (only radiation is fully implemented).
"""

from __future__ import annotations

from .irf import (
    impulse_response_function,
    added_mass_damping_from_irf,
    infinite_frequency_added_mass,
)
from .transient import (
    transient_radiation_force,
    step_start_radiation,
    impulse_response_radiation,
    energy_radiation,
)
from .verification import (
    hemisphere_transient_verification,
    step_start_verification,
    energy_conservation_verification,
    zero_response_verification,
)

__all__ = [
    "impulse_response_function",
    "added_mass_damping_from_irf",
    "infinite_frequency_added_mass",
    "transient_radiation_force",
    "step_start_radiation",
    "impulse_response_radiation",
    "energy_radiation",
    "hemisphere_transient_verification",
    "step_start_verification",
    "energy_conservation_verification",
    "zero_response_verification",
]
