"""Shallow water hydrodynamics: squat & bank effect kernels.

Pure functions for Eryuzlu squat and Vantorre bank-effect models.
All inputs/outputs use SI units.  No IO, no global mutable state.

Provenance:
  - Squat: Eryuzlu & Aksel (1980), Norbin (1973)
  - Bank effect: Vantorre et al. (2000), Hughes (2013)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.81  # gravitational acceleration [m/s^2]


@dataclass(frozen=True)
class SquatResult:
    squat_max_m: float
    cs_coeff: float
    fn: float
    depth_ratio: float


@dataclass(frozen=True)
class BankEffectResult:
    fy_n: float
    mz_nm: float
    k_coeff: float
    blockage_ratio: float


@dataclass(frozen=True)
class SafetyEnvelopeResult:
    safe: bool
    squat_m: float
    clearance_m: float
    fy_n: float
    rudder_limit_n: float
    reason: str


def eryuzlu_cs(cb: float, lb_ratio: float) -> float:
    """Eryuzlu squat coefficient C_s as a function of C_b and L/B.

    Empirical fit to Eryuzlu & Aksel (1980) data:
      C_s = 0.1 * C_b^0.8 * (L/B)^0.2
    Valid for 0.4 <= C_b <= 0.9, 3 <= L/B <= 12.
    """
    if not (0.4 <= cb <= 0.9):
        raise ValueError(f"C_b out of range [0.4, 0.9], got {cb}")
    if not (3.0 <= lb_ratio <= 12.0):
        raise ValueError(f"L/B out of range [3, 12], got {lb_ratio}")
    return 0.1 * (cb ** 0.8) * (lb_ratio ** 0.2)


def squat_max(
    length_m: float,
    beam_m: float,
    draft_m: float,
    cb: float,
    speed_ms: float,
    depth_m: float,
) -> SquatResult:
    """Compute maximum squat using Eryuzlu formula.

    squat_max = C_s * V^2 / (g * (h - T))
    """
    if length_m <= 0 or beam_m <= 0 or draft_m <= 0:
        raise ValueError("Length, beam, draft must be positive")
    if speed_ms <= 0:
        raise ValueError("Speed must be positive")
    if depth_m <= draft_m:
        raise ValueError(f"Depth {depth_m} must be greater than draft {draft_m}")

    lb_ratio = length_m / beam_m
    cs = eryuzlu_cs(cb, lb_ratio)
    fn = speed_ms / math.sqrt(G * length_m)
    depth_ratio = depth_m / draft_m

    squat = cs * (speed_ms ** 2) / (G * (depth_m - draft_m))
    return SquatResult(
        squat_max_m=squat,
        cs_coeff=cs,
        fn=fn,
        depth_ratio=depth_ratio,
    )


def vantorre_fy(
    length_m: float,
    beam_m: float,
    draft_m: float,
    speed_ms: float,
    rho_kg_m3: float,
    d_bank_m: float,
) -> BankEffectResult:
    """Compute bank-effect lateral force using Vantorre formula.

    F_y = k * rho * V^2 * L * T * (B / d_bank)^2
    M_z = F_y * L / 4
    """
    if length_m <= 0 or beam_m <= 0 or draft_m <= 0:
        raise ValueError("Length, beam, draft must be positive")
    if speed_ms <= 0:
        raise ValueError("Speed must be positive")
    if rho_kg_m3 <= 0:
        raise ValueError("Density must be positive")
    if d_bank_m <= beam_m:
        raise ValueError(f"d_bank {d_bank_m} must be greater than beam {beam_m}")

    blockage = beam_m / d_bank_m
    # k coefficient: typical value for open channel, calibrated to Vantorre data
    k = 0.15 * (1.0 + 0.5 * blockage)  # slight increase with blockage
    fy = k * rho_kg_m3 * (speed_ms ** 2) * length_m * draft_m * (blockage ** 2)
    mz = fy * length_m / 4.0

    return BankEffectResult(
        fy_n=fy,
        mz_nm=mz,
        k_coeff=k,
        blockage_ratio=blockage,
    )


def safety_envelope(
    squat_m: float,
    clearance_m: float,
    fy_n: float,
    rudder_limit_n: float,
) -> SafetyEnvelopeResult:
    """Determine if the vessel is in a safe operating envelope.

    Safe if: squat < clearance AND |F_y| < rudder_limit
    """
    squat_ok = squat_m < clearance_m
    force_ok = abs(fy_n) < rudder_limit_n

    if squat_ok and force_ok:
        return SafetyEnvelopeResult(
            safe=True,
            squat_m=squat_m,
            clearance_m=clearance_m,
            fy_n=fy_n,
            rudder_limit_n=rudder_limit_n,
            reason="OK",
        )
    else:
        reasons = []
        if not squat_ok:
            reasons.append(f"squat {squat_m:.2f}m >= clearance {clearance_m:.2f}m")
        if not force_ok:
            reasons.append(f"|F_y| {abs(fy_n):.2f}N >= rudder limit {rudder_limit_n:.2f}N")
        return SafetyEnvelopeResult(
            safe=False,
            squat_m=squat_m,
            clearance_m=clearance_m,
            fy_n=fy_n,
            rudder_limit_n=rudder_limit_n,
            reason="; ".join(reasons),
        )
