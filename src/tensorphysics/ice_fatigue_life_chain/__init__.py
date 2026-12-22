"""Ice-induced vibration fatigue life prediction chain.

Chain: ice-structure coupled time history -> rainflow (ASTM E1049-85)
-> S-N (DNV-RP-C203 D-grade weld) -> Miner accumulation -> fatigue life
T_fatigue = T_sim / D, with Monte Carlo 5%-95% confidence interval.

This is a fresh-frontier node (p262w2-n06-physics-ice-fatigue). It is
deliberately separate from the pre-existing ``ice_fatigue`` /
``ice_fatigue_life`` / ``ice_wave_fatigue`` packages so that the
acceptance criteria (a)-(g) are evaluated on a self-contained,
independently verifiable implementation.
"""

from .rainflow import rainflow_count, turning_points
from .sn_curve import DNV_SN_D, SNCurve, sn_fit_r2
from .miner import miner_damage, fatigue_life
from .ice_load import ice_load_time_history
from .structure import SDOF, sdo_response
from .monte_carlo import monte_carlo_life
from .pipeline import run_ice_fatigue_chain

__all__ = [
    "rainflow_count",
    "turning_points",
    "DNV_SN_D",
    "SNCurve",
    "sn_fit_r2",
    "miner_damage",
    "fatigue_life",
    "ice_load_time_history",
    "SDOF",
    "sdo_response",
    "monte_carlo_life",
    "run_ice_fatigue_chain",
]
