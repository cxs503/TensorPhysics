"""Physical constants and ice-property defaults (with provenance).

Every value carries a literature anchor so the report's error table can be
traced to a source (zero hand-copying: the report generator imports these).

Provenance
----------
- RHO_W  = 1025 kg/m^3 : standard seawater density.
- G      = 9.81 m/s^2  : standard gravity.
- E_ICE  = 2.0e9 Pa    : Young's modulus of first-year sea ice, 1.5-2.5 GPa
                         (Coon, Dugan & Hsu 1974; Assadi & Jones 1981).
- NU_ICE = 0.3         : Poisson ratio of ice (Assadi & Jones 1981).
- ETA_LOSS = 0.01      : flexural loss factor of sea ice, 0.005-0.05
                         (Squire 2007, "Wave attenuation by sea ice",
                         Cold Regions Science and Technology 48:157-168).
- SIGMA_FLEX = 0.3e6 Pa: flexural (bending) strength of first-year ice,
                         experimental range 0.1-0.5 MPa (Jones 1971;
                         Coon et al. 1974; Assadi & Jones 1981).  0.3 MPa is
                         the central design value.
- L_FLOE = 50.0 m       : mean floe size of a marginal (broken) ice field,
                         typical 10-100 m (marginal-ice-zone observations).
- C_SCATTER = 1.0       : dimensionless floe-edge scattering coefficient
                         (model parameter, O(1); sensitivity noted in report).
"""

from dataclasses import dataclass

G = 9.81            # m/s^2
RHO_W = 1025.0      # kg/m^3
E_ICE = 2.0e9       # Pa
NU_ICE = 0.3        # -
ETA_LOSS = 0.01     # -
SIGMA_FLEX = 0.3e6  # Pa
L_FLOE = 50.0       # m
C_SCATTER = 1.0     # -


@dataclass(frozen=True)
class IceProperties:
    """Bundle of ice-field parameters used by the coupling model."""

    h_ice: float = 0.5        # m, ice thickness
    E: float = E_ICE          # Pa
    nu: float = NU_ICE        # -
    eta: float = ETA_LOSS     # -
    sigma_flex: float = SIGMA_FLEX  # Pa
    L_floe: float = L_FLOE    # m
    C_scatter: float = C_SCATTER    # -


def default_ice(h_ice: float = 0.5) -> IceProperties:
    """Default first-year marginal-ice properties for a given thickness."""
    return IceProperties(h_ice=h_ice)
