"""Rate-dependent crystal plasticity constitutive model for sea ice Ih.

Implements the full plastic channel for hexagonal ice Ih:

  - Hexagonal slip systems (basal / prism / pyramidal) with Schmid factor
    m = cos(phi) * cos(lambda)
  - Taylor upper bound (equal-strain, linear-programme minimisation of
    total slip rate) and Sachs lower bound (equal-stress, max-Schmid
    single-crystal yield)
  - Hall-Petch grain-size law  sigma_y = sigma_0 + k * d^(-1/2)
  - Arrhenius rate sensitivity  edot = edot_0 * exp(-Q/RT) * (tau/tau_0)^n
  - Three-anchor cross-check:  Taylor >= experimental >= Sachs
  - Elastic-perfectly-plastic flow with energy-conservation audit

References
----------
- Schulson, E.M. (1999). J. Glaciol. 45, 1-42.
- Timco, G.W. & Frederking, R.M.W. (2007). Cold Reg. Sci. Technol. 47, 299-311.
- Dempsey, J.P. et al. (1999). Eng. Fract. Mech. 63, 1-18.
- Ristow, M. (2000). J. Glaciol. 46, 23-31.
- Mair, D.L. et al. (2002). J. Glaciol. 48, 305-314.
"""

from .slip_systems import (
    SlipSystem,
    hexagonal_slip_systems,
    schmid_factor,
    max_schmid_factor,
)
from .taylor_sachs import (
    taylor_factor,
    taylor_yield_stress,
    sachs_yield_stress,
    three_anchor_check,
)
from .hall_petch import hall_petch_yield, HallPetchParams
from .rate_dependence import (
    RateDependenceParams,
    strain_rate,
    calibrate_rate_params,
)
from .constitutive import (
    IceCrystalPlasticity,
    ConstitutiveState,
)
from .literature import (
    LITERATURE_TAU_C,
    LITERATURE_HP_K,
    LITERATURE_Q,
    LITERATURE_N,
    LITERATURE_SIGMA_Y,
)

__all__ = [
    "SlipSystem",
    "hexagonal_slip_systems",
    "schmid_factor",
    "max_schmid_factor",
    "taylor_factor",
    "taylor_yield_stress",
    "sachs_yield_stress",
    "three_anchor_check",
    "hall_petch_yield",
    "HallPetchParams",
    "RateDependenceParams",
    "strain_rate",
    "calibrate_rate_params",
    "IceCrystalPlasticity",
    "ConstitutiveState",
    "LITERATURE_TAU_C",
    "LITERATURE_HP_K",
    "LITERATURE_Q",
    "LITERATURE_N",
    "LITERATURE_SIGMA_Y",
]
