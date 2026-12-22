"""Dimensionless-parameter metrics for solver applicability mapping.

These metrics model the *expected* behaviour of LBM / FEM / DEM solvers as a
function of the governing dimensionless numbers (Reynolds Re, Mach Ma, Knudsen Kn,
Froude Fr).  They are **not** full solvers — they are analytic envelopes that
approximate the known validity ranges of each method, so the applicability probe
can detect boundaries without running a full simulation.

Every function returns ``{"value": float, "reference": float, "flags": {...}}``
readable by the evaluator layer.  The ``value`` is a *dimensionless error proxy*
that grows when the solver is pushed outside its physical regime.
"""
from __future__ import annotations

import math

__all__ = [
    "lbm_reynolds_error",
    "lbm_mach_error",
    "lbm_knudsen_error",
    "fem_reynolds_error",
    "fem_mach_error",
    "fem_froude_error",
    "dem_reynolds_error",
    "dem_froude_error",
    "dem_knudsen_error",
    "combined_solver_error",
]


# ---------------------------------------------------------------------------
# LBM dimensionless-parameter metrics
# ---------------------------------------------------------------------------

def lbm_reynolds_error(Re: float, *, amplitude: float = 1.0,
                       low: float = 1.0, high: float = 3000.0) -> dict:
    """LBM Reynolds-number error proxy.

    LBM is valid for moderate Re (inertial effects dominate viscous subgrid).
    Below Re~1 the continuum assumption breaks; above Re~3000 turbulence
    requires subgrid models not present in standard LBM.
    """
    Re = float(Re)
    if Re <= 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    # Error proxy: grows outside [low, high]
    if low <= Re <= high:
        # Inside range: small numerical error proxy
        value = amplitude * 0.01 * (1.0 + abs(math.log10(Re / 100.0)))
    elif Re < low:
        # Below low Re: continuum breakdown
        value = amplitude * (low / Re) ** 2
    else:
        # Above high Re: unresolved turbulence
        value = amplitude * (Re / high) ** 1.5
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "lbm_re_valid": low <= Re <= high}}


def lbm_mach_error(Ma: float, *, amplitude: float = 1.0,
                     low: float = 0.0, high: float = 0.3) -> dict:
    """LBM Mach-number error proxy.

    LBM is weakly compressible; Ma > 0.3 introduces significant compressibility
    errors (density variations > 5%).
    """
    Ma = float(Ma)
    if Ma < 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Ma <= high:
        value = amplitude * 0.005 * (Ma / high) ** 2
    else:
        value = amplitude * (Ma / high) ** 3
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "lbm_ma_valid": low <= Ma <= high}}


def lbm_knudsen_error(Kn: float, *, amplitude: float = 1.0,
                       low: float = 0.0, high: float = 0.01) -> dict:
    """LBM Knudsen-number error proxy.

    LBM assumes continuum; Kn > 0.01 means molecular effects dominate.
    """
    Kn = float(Kn)
    if Kn < 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Kn <= high:
        value = amplitude * 0.01 * (Kn / high)
    else:
        value = amplitude * (Kn / high) ** 2
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "lbm_kn_valid": low <= Kn <= high}}


# ---------------------------------------------------------------------------
# FEM dimensionless-parameter metrics
# ---------------------------------------------------------------------------

def fem_reynolds_error(Re: float, *, amplitude: float = 1.0,
                        low: float = 1.0, high: float = 1e6) -> dict:
    """FEM Reynolds-number error proxy.

    FEM (Navier-Stokes) is valid across a wide Re range with proper turbulence
    modeling. Below Re~1 Stokes flow; above Re~1e6 requires LES/DNS.
    """
    Re = float(Re)
    if Re <= 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Re <= high:
        value = amplitude * 0.02 * (1.0 + abs(math.log10(Re / 1000.0)))
    elif Re < low:
        value = amplitude * (low / Re) ** 1.5
    else:
        value = amplitude * (Re / high) ** 2
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "fem_re_valid": low <= Re <= high}}


def fem_mach_error(Ma: float, *, amplitude: float = 1.0,
                    low: float = 0.0, high: float = 5.0) -> dict:
    """FEM Mach-number error proxy.

    FEM (compressible NS) handles Ma up to ~5 with shock-capturing.
    """
    Ma = float(Ma)
    if Ma < 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Ma <= high:
        value = amplitude * 0.03 * (Ma / high) ** 2
    else:
        value = amplitude * (Ma / high) ** 3
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "fem_ma_valid": low <= Ma <= high}}


def fem_froude_error(Fr: float, *, amplitude: float = 1.0,
                      low: float = 0.1, high: float = 3.0) -> dict:
    """FEM Froude-number error proxy.

    FEM free-surface (VOF/LevelSet) valid for Fr ~ 0.1-3.
    """
    Fr = float(Fr)
    if Fr <= 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Fr <= high:
        value = amplitude * 0.02 * (1.0 + abs(math.log10(Fr / 1.0)))
    elif Fr < low:
        value = amplitude * (low / Fr) ** 2
    else:
        value = amplitude * (Fr / high) ** 1.5
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "fem_fr_valid": low <= Fr <= high}}


# ---------------------------------------------------------------------------
# DEM dimensionless-parameter metrics
# ---------------------------------------------------------------------------

def dem_reynolds_error(Re: float, *, amplitude: float = 1.0,
                        low: float = 0.01, high: float = 1000.0) -> dict:
    """DEM Reynolds-number error proxy.

    DEM particle-scale: Re based on particle diameter. Valid for moderate Re.
    """
    Re = float(Re)
    if Re < 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Re <= high:
        value = amplitude * 0.015 * (1.0 + abs(math.log10(Re / 10.0)))
    elif Re < low:
        value = amplitude * (low / Re) ** 2
    else:
        value = amplitude * (Re / high) ** 1.5
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "dem_re_valid": low <= Re <= high}}


def dem_froude_error(Fr: float, *, amplitude: float = 1.0,
                      low: float = 0.01, high: float = 100.0) -> dict:
    """DEM Froude-number error proxy.

    DEM granular flow: Fr based on particle velocity and gravity.
    """
    Fr = float(Fr)
    if Fr <= 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Fr <= high:
        value = amplitude * 0.01 * (1.0 + abs(math.log10(Fr / 1.0)))
    elif Fr < low:
        value = amplitude * (low / Fr) ** 2
    else:
        value = amplitude * (Fr / high) ** 1.5
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "dem_fr_valid": low <= Fr <= high}}


def dem_knudsen_error(Kn: float, *, amplitude: float = 1.0,
                       low: float = 0.0, high: float = 0.1) -> dict:
    """DEM Knudsen-number error proxy.

    DEM particle-gas: Kn based on particle diameter and mean free path.
    """
    Kn = float(Kn)
    if Kn < 0:
        return {"value": float("inf"), "reference": 0.0,
                "flags": {"finite": False, "invalid": True}}
    if low <= Kn <= high:
        value = amplitude * 0.01 * (Kn / high)
    else:
        value = amplitude * (Kn / high) ** 2
    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value), "dem_kn_valid": low <= Kn <= high}}


# ---------------------------------------------------------------------------
# Combined solver error (multi-axis)
# ---------------------------------------------------------------------------

def combined_solver_error(Re: float, Ma: float = 0.0, Kn: float = 0.0, Fr: float = 0.0,
                           solver: str = "lbm", *,
                           tolerance: float = 0.1) -> dict:
    """Combined dimensionless-parameter error for a solver.

    Aggregates individual parameter errors into a single proxy.
    ``solver`` selects the metric family: "lbm", "fem", or "dem".
    """
    solver = solver.lower()
    if solver == "lbm":
        re_val = lbm_reynolds_error(Re)
        ma_val = lbm_mach_error(Ma)
        kn_val = lbm_knudsen_error(Kn)
        value = (re_val["value"] + ma_val["value"] + kn_val["value"]) / 3.0
        valid = (re_val["flags"].get("lbm_re_valid", False) and
                 ma_val["flags"].get("lbm_ma_valid", False) and
                 kn_val["flags"].get("lbm_kn_valid", False))
    elif solver == "fem":
        re_val = fem_reynolds_error(Re)
        ma_val = fem_mach_error(Ma)
        fr_val = fem_froude_error(Fr)
        value = (re_val["value"] + ma_val["value"] + fr_val["value"]) / 3.0
        valid = (re_val["flags"].get("fem_re_valid", False) and
                 ma_val["flags"].get("fem_ma_valid", False) and
                 fr_val["flags"].get("fem_fr_valid", False))
    elif solver == "dem":
        re_val = dem_reynolds_error(Re)
        fr_val = dem_froude_error(Fr)
        kn_val = dem_knudsen_error(Kn)
        value = (re_val["value"] + fr_val["value"] + kn_val["value"]) / 3.0
        valid = (re_val["flags"].get("dem_re_valid", False) and
                 fr_val["flags"].get("dem_fr_valid", False) and
                 kn_val["flags"].get("dem_kn_valid", False))
    else:
        return {"value": float("nan"), "reference": 0.0,
                "flags": {"finite": False, "invalid_solver": True}}

    return {"value": float(value), "reference": 0.0,
            "flags": {"finite": math.isfinite(value),
                      "solver_valid": valid,
                      "solver": solver,
                      "Re": Re, "Ma": Ma, "Kn": Kn, "Fr": Fr}}
