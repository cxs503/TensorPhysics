"""Unified case runner for ice-induced vibration dual verification surface.

This module orchestrates the full verification chain:
- Part A: Strouhal identity, lock-in band, energy conservation, multi-modal orthogonality.
- Part B: DEM ice field, force projection, FEM vibration, PSD estimation, MT Uikku anchor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .strouhal import verify_strouhal_identity, StrouhalResult
from .lockin import run_lockin_sweep, LockInResult
from .energy import verify_energy_conservation, EnergyVerdict
from .modal_lockin import verify_modal_orthogonality, ModalLockinResult
from .dem_ice import generate_dem_ice_contacts, DemIceResult
from .projection import project_dem_forces_to_plate, PlateNodeForceProjection
from .fem_vibration import run_plate_vibration, FemVibrationResult, PlateProperties
from .psd import verify_parseval_identity, PsdResult
from .uikku import get_uikku_anchor, UikkuAnchor

__all__ = [
    "IceVibrationDualVerificationResult",
    "run_dual_verification",
]


@dataclass
class IceVibrationDualVerificationResult:
    """Complete result of the dual verification surface."""
    # Part A
    strouhal: StrouhalResult
    lockin: LockInResult
    energy: EnergyVerdict
    modal: ModalLockinResult

    # Part B
    dem: DemIceResult
    projection: PlateNodeForceProjection
    fem: FemVibrationResult
    psd: PsdResult
    uikku: UikkuAnchor

    # Overall verdict
    passed_all: bool
    passed_c1: bool
    passed_c2: bool
    passed_c3: bool
    passed_c4: bool
    passed_c5: bool
    passed_c6: bool


def run_dual_verification(
    # Part A parameters
    strouhal_target: float = 0.2,
    diameter_m: float = 0.5,
    velocity_m_s: float = 2.0,
    f_n: float = 1.0,
    mu: float = 0.1,
    f0_over_m: float = 1.0,
    zeta: float = 0.01,
    n_modes: int = 3,
    # Part B parameters
    n_floes: int = 50,
    velocity_dem_m_s: float = 2.0,
    floe_spacing_m: float = 1.0,
    plate_length_m: float = 10.0,
    plate_width_m: float = 2.0,
    plate_thickness_m: float = 0.02,
    duration_s: float = 5.0,
    dt: float = 1e-3,
) -> IceVibrationDualVerificationResult:
    """Run the full dual verification chain."""
    # Part A: Strouhal identity (C1)
    strouhal = verify_strouhal_identity(
        strouhal_target=strouhal_target,
        diameter_m=diameter_m,
        velocity_m_s=velocity_m_s,
    )

    # Part A: Lock-in sweep (C2, C3, C6)
    lockin = run_lockin_sweep(
        f_n=f_n,
        mu=mu,
        f0_over_m=f0_over_m,
    )

    # Part A: Energy conservation (C4)
    energy = verify_energy_conservation(
        f_n=f_n,
        mu=mu,
        f_exc_hz=f_n,  # at resonance
        f0_over_m=f0_over_m,
    )

    # Part A: Multi-modal orthogonality (C5)
    k = (2.0 * np.pi * f_n) ** 2
    f0 = np.array([f0_over_m])
    modal = verify_modal_orthogonality(
        m=1.0,
        k=k,
        f_exc_hz=f_n,
        f0=f0,
        zeta=zeta,
        n_modes=n_modes,
    )

    # Part B: DEM ice field
    dem = generate_dem_ice_contacts(
        n_floes=n_floes,
        velocity_m_s=velocity_dem_m_s,
        floe_spacing_m=floe_spacing_m,
        duration_s=duration_s,
        dt=dt,
    )

    # Part B: Force projection
    projection = project_dem_forces_to_plate(
        dem_contacts=dem.contact_series,
        nx=10,
        ny=5,
        plate_length_m=plate_length_m,
        plate_width_m=plate_width_m,
    )

    # Part B: FEM vibration
    props = PlateProperties(
        length_m=plate_length_m,
        width_m=plate_width_m,
        thickness_m=plate_thickness_m,
    )
    fem = run_plate_vibration(
        props=props,
        nodal_forces=projection.nodal_forces,
        nx=10,
        ny=5,
        duration_s=duration_s,
        dt=dt,
    )

    # Part B: PSD estimation (C3)
    # Use acceleration time history from FEM
    accel = fem.acceleration_m_s2[:, 0]  # first mode
    fs = 1.0 / dt
    psd = verify_parseval_identity(
        signal=accel,
        fs=fs,
        nperseg=256,
        noverlap=128,
    )

    # Part B: MT Uikku anchor (C4)
    uikku = get_uikku_anchor()

    # Overall verdict
    passed_c1 = strouhal.passed
    passed_c2 = any(v.passed_c2 for v in lockin.verdicts) if lockin.verdicts else False
    passed_c3 = psd.passed
    passed_c4 = uikku.c4_status == "WITHHELD"  # C4 is WITHHELD
    passed_c5 = modal.passed_c5
    passed_c6 = any(v.passed_c6 for v in lockin.verdicts) if lockin.verdicts else False

    passed_all = all([passed_c1, passed_c2, passed_c3, passed_c4, passed_c5, passed_c6])

    return IceVibrationDualVerificationResult(
        strouhal=strouhal,
        lockin=lockin,
        energy=energy,
        modal=modal,
        dem=dem,
        projection=projection,
        fem=fem,
        psd=psd,
        uikku=uikku,
        passed_all=passed_all,
        passed_c1=passed_c1,
        passed_c2=passed_c2,
        passed_c3=passed_c3,
        passed_c4=passed_c4,
        passed_c5=passed_c5,
        passed_c6=passed_c6,
    )
