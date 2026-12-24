"""Upstream adapter layer (contract-parallel mode).

The ice-navigation accuracy budget consumes the outputs of the *in-flight*
upstream nodes of campaign 9047:

* ``n01`` -- ice-resistance unification (Lindqvist canonical, in flight
  ``m34434``, ship-performance-platform);
* ``n02`` -- open-water propulsion (``KT/KQ/eta0``, in flight ``m34435``,
  ship-performance-platform);
* ``n05`` -- MMG-type ice manoeuvring / concentration response (in flight
  ``m34695``, TensorPhysics);
* ``n08`` -- propeller-ice torque (``ice_torque_pulsation``);
* ``n09`` -- LBM-DEM energy closure (``P_iface`` identity).

Per the *contract-parallel* discipline, this module is the **only** place
that depends on the upstream interfaces.  It declares the inferred
``interface_contract`` (data structures / units / call surface / file
formats) and provides thin ``get_*`` accessors that read the upstream
artifacts from the registry.  When an upstream lands with a different
interface, only this module changes -- the chain and the propagation layers
are untouched.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .artifact_ingest import ArtifactRegistry

#: The inferred interface contract (written verbatim into the report JSON).
#: This is the *contract* the upstream nodes are expected to honour; the
#: adapter reads whatever the registry provides and maps it to the chain.
INTERFACE_CONTRACT: Dict[str, Any] = {
    "n01_ice_resistance": {
        "module": "backend/services/ice_resistance_canonical.py",
        "call": "ice_resistance_canonical(h_m, V_ms, ship, sigma_c_Pa, sigma_f_Pa, mu)",
        "returns": {
            "R_crush_N": "crushing component [N]",
            "R_break_N": "bending component [N]",
            "R_sub_N": "submersion component [N]",
            "R_total_N": "total [N]",
        },
        "units": "SI (m, s, N)",
        "uncertainty": "sigma_c/sigma_f/mu as LITERATURE-INTERVAL (see n03 artifact)",
    },
    "n02_open_water_prop": {
        "module": "backend/modules/open_water_prop/",
        "call": "open_water_kt_kq(J, P_D, Ae_A0) -> (KT, KQ, eta0)",
        "identity": "eta0 = J * KT / (2 * pi * KQ)  (Carlton 2007)",
        "units": "J = V/(n*D) [-], KT [-], KQ [-], eta0 [-]",
        "uncertainty": "KQ(J) monotone dKQ/dJ < 0; P/D sensitivity >= 30 %",
    },
    "n05_ice_concentration": {
        "module": "src/tensorphysics/ice_accuracy_budget/chain.py (D(c) branch)",
        "call": "coverage_decay(c, c_crit=0.6) -> D",
        "law": "D = c (clearing) | D = c + (1-c) A w (packing)",
        "uncertainty": "hump semi-empirical mixing-law worst gate 12.63 %",
    },
    "n08_propeller_ice_torque": {
        "module": "src/tensorphysics/propeller_hull_ice_coupling/",
        "call": "ice_torque_pulsation(rpm, ice_concentration, floe_size)",
        "returns": "Q(t) time-domain signal [N m] (sinusoid + random phase)",
        "units": "N m, Hz",
        "uncertainty": "torque pulsation amplitude (see n08 artifact)",
    },
    "n09_lbm_dem_energy": {
        "module": "src/tensorphysics/lbm_dem_momentum/",
        "identity": "P_iface = sum_links 0.5 (f_i + f_ibar) (u_w . c_i) + 0.5 rho (du)^2",
        "status": "energy residual 15.6 % - 152 % (honest FAIL, n07 artifact)",
    },
    "artifact_format": {
        "schema": "artifacts/ice_accuracy_budget/*.json",
        "fields": [
            "artifact_id",
            "source_mission",
            "source_node",
            "uncertainty_inputs[].{name,distribution,params,mean,cov,nominal}",
        ],
        "sha256": "computed at registration, re-verified on every load",
    },
}


@dataclass
class UpstreamAdapter:
    """Thin adapter: read upstream artifacts and expose chain-ready values."""

    registry: ArtifactRegistry

    def get_ice_property_uncertainty(self) -> Dict[str, Any]:
        """n03: ice-property distributions (sigma_b / h / mu)."""
        return {
            u.name: u.as_dict()
            for u in self.registry.load("n03_ice_property_uncertainty")
        }

    def get_resistance_model_error(self) -> Dict[str, Any]:
        """n05: Lindqvist model-form error + concentration response error."""
        out: Dict[str, Any] = {}
        for u in self.registry.load("n05_ice_resistance_benchmark"):
            out[u.name] = u.nominal
        return out

    def get_lindqvist_reference_error(self) -> float:
        """n04: Lindqvist reference-implementation error (<= 5 %)."""
        for u in self.registry.load("n04_lindqvist_reference"):
            if u.name == "lindqvist_reference_error":
                return u.nominal
        return 0.05

    def get_open_water_prop_contract(self) -> Dict[str, Any]:
        """n02: open-water propulsion contract (in flight)."""
        return dict(INTERFACE_CONTRACT["n02_open_water_prop"])

    def get_propeller_ice_torque(self) -> Dict[str, Any]:
        """n08: propeller-ice torque pulsation (in flight)."""
        try:
            return {
                u.name: u.as_dict()
                for u in self.registry.load("n08_propeller_ice_torque")
            }
        except KeyError:
            return {"status": "in_flight", "contract": INTERFACE_CONTRACT["n08_propeller_ice_torque"]}

    def get_lbm_dem_energy(self) -> Dict[str, Any]:
        """n09: LBM-DEM energy closure (honest FAIL)."""
        try:
            return {
                u.name: u.as_dict()
                for u in self.registry.load("n07_lbm_dem_momentum")
            }
        except KeyError:
            return {"status": "in_flight", "contract": INTERFACE_CONTRACT["n09_lbm_dem_energy"]}

    def as_dict(self) -> Dict[str, Any]:
        return {
            "interface_contract": INTERFACE_CONTRACT,
            "n03_ice_property": self.get_ice_property_uncertainty(),
            "n05_resistance_model_error": self.get_resistance_model_error(),
            "n04_lindqvist_reference_error": self.get_lindqvist_reference_error(),
            "n02_open_water_prop": self.get_open_water_prop_contract(),
            "n08_propeller_ice_torque": self.get_propeller_ice_torque(),
            "n09_lbm_dem_energy": self.get_lbm_dem_energy(),
        }


def interface_contract() -> Dict[str, Any]:
    """Return the inferred upstream interface contract (for the report)."""
    return dict(INTERFACE_CONTRACT)
