"""Literature anchor values for Ih sea-ice crystal plasticity.

All values are literature anchors used for the three-anchor cross-check
and for calibration acceptance (k within 15%, Q and n within 20%).

Sources
-------
- tau_c (basal critical resolved shear stress, -10 C, 1e-3 1/s):
  Ristow (2000) J. Glaciol. 46, 23-31: 0.05-0.2 MPa; mid 0.1 MPa.
- Hall-Petch slope k for ice compressive strength:
  Schulson (1999) J. Glaciol. 45, 1-42: k ~ 0.05-0.15 MPa m^1/2;
  mid 0.10 MPa m^1/2.
- Activation energy Q (dislocation creep of ice):
  Mair et al. (2002) J. Glaciol. 48, 305-314: 100-140 kJ/mol; mid 110.
- Stress exponent n (dislocation creep):
  Mair et al. (2002): n ~ 2.5-3.5; mid 3.0.
- Polycrystalline yield stress (uniaxial compression, -10 C, 1e-3 1/s):
  Schulson (1999): ~0.3-0.6 MPa at yield (pre-peak); mid 0.45 MPa.
"""

from __future__ import annotations

# Critical resolved shear stress for basal slip [Pa]
LITERATURE_TAU_C = 1.0e5          # 0.10 MPa
LITERATURE_TAU_C_RANGE = (5.0e4, 2.0e5)

# Hall-Petch slope [Pa m^1/2]
LITERATURE_HP_K = 1.0e5           # 0.10 MPa m^1/2
LITERATURE_HP_K_RANGE = (5.0e4, 1.5e5)

# Intrinsic (d -> 0) strength [Pa]
LITERATURE_SIGMA_0 = 1.0e5        # 0.10 MPa

# Activation energy [J/mol]
LITERATURE_Q = 1.10e5             # 110 kJ/mol
LITERATURE_Q_RANGE = (1.0e5, 1.4e5)

# Stress exponent [-]
LITERATURE_N = 3.0
LITERATURE_N_RANGE = (2.5, 3.5)

# Reference strain-rate prefactor [1/s]
LITERATURE_EDOT_0 = 1.0e19

# Reference stress for the (tau/tau_0)^n term [Pa]
LITERATURE_TAU_0 = 1.0e6          # 1 MPa

# Polycrystalline experimental yield stress [Pa] (mid of 0.3-0.6 MPa band)
LITERATURE_SIGMA_Y = 4.5e5
LITERATURE_SIGMA_Y_RANGE = (3.0e5, 6.0e5)

# Reference temperature / strain rate for anchors
T_REF_K = 263.15                  # -10 C
EDOT_REF = 1.0e-3                 # 1/s
