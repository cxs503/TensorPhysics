"""HTTP API for Ship Ice Resistance (SIR) calculation.

Exposes ``POST /api/v1/ice/resistance`` returning the Lindqvist (1989)
level-ice resistance resolved into its three components (crushing, bending,
submergence) along with domain-validation flags.

Run standalone with ``uvicorn tensorphysics.ice.api:app``.
"""
from __future__ import annotations

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, Field

from tensorphysics.ice.resistance import (
    DomainLimits,
    IceDomainError,
    ShipGeometry,
    level_ice_resistance,
)

# ---------------------------------------------------------------------------
# request / response schemas
# ---------------------------------------------------------------------------


class ShipGeometryRequest(BaseModel):
    """Mono-hull ship geometry (matches ``tensorphysics.ice.resistance.ShipGeometry``)."""

    name: str = "PC6 reference ship"
    L_pp: float = Field(150.0, gt=0.0, description="Length between perpendiculars [m]")
    B: float = Field(24.0, gt=0.0, description="Moulded breadth [m]")
    T: float = Field(8.5, gt=0.0, description="Moulded draught [m]")
    bow_angle_deg: float = Field(30.0, gt=0.0, lt=90.0, description="Waterline bow half-angle [deg]")
    flare_deg: float = Field(25.0, gt=0.0, lt=90.0, description="Bow flare angle from horizontal [deg]")
    displacement_t: float = Field(21000.0, gt=0.0, description="Displacement [t]")
    installed_power_MW: float = Field(22.0, gt=0.0, description="Installed shaft power [MW]")
    eta_D: float = Field(0.55, gt=0.0, le=1.0, description="Total propulsive efficiency")


class IceResistanceRequest(BaseModel):
    """Input payload for the Lindqvist level-ice resistance calculation."""

    h: float = Field(..., gt=0.0, description="Level ice thickness [m]")
    V: float = Field(..., ge=0.0, description="Ship speed [m/s]")
    ship: ShipGeometryRequest = ShipGeometryRequest()
    sigma_c: float = Field(5.0e6, gt=0.0, description="Effective ice crushing strength [Pa]")
    sigma_f: float = Field(0.5e6, gt=0.0, description="Sea-ice flexural strength [Pa]")
    mu: float = Field(0.15, gt=0.0, description="Hull-ice friction coefficient")
    strict: bool = Field(False, description="Refuse out-of-domain requests (default: clip & flag)")


class IceResistanceResponse(BaseModel):
    """Response payload from the Lindqvist resistance evaluator."""

    status: str
    state: str
    h_m: float
    V_ms: float
    V_kn: float
    R_crush_N: float
    R_break_N: float
    R_submersion_N: float
    R_total_N: float
    R_total_kN: float
    C_crush: float
    C_break: float
    C_submersion: float
    Fr_h: float
    Fr_L: float
    flags: list[str]
    domain_ok: bool
    requested: dict


# ---------------------------------------------------------------------------
# router
# ---------------------------------------------------------------------------


router = APIRouter(prefix="/api/v1/ice", tags=["ice-resistance"])


@router.post("/resistance", response_model=IceResistanceResponse)
def calculate_ice_resistance(req: IceResistanceRequest) -> dict:
    """Lindqvist (1989) level-ice resistance: crushing + bending + submergence.

    Returns component-resolved resistance in Newtons and kiloNewtons, Froude
    numbers, and domain-validation flags.  When ``strict=False`` (default)
    out-of-domain inputs are clipped to the validity envelope and flagged;
    when ``strict=True`` an ``IceDomainError`` is raised (mapped to 422).
    """

    ship = ShipGeometry(
        name=req.ship.name,
        L_pp=req.ship.L_pp,
        B=req.ship.B,
        T=req.ship.T,
        bow_angle_deg=req.ship.bow_angle_deg,
        flare_deg=req.ship.flare_deg,
        displacement_t=req.ship.displacement_t,
        installed_power_MW=req.ship.installed_power_MW,
        eta_D=req.ship.eta_D,
    )

    try:
        result = level_ice_resistance(
            h=req.h,
            V=req.V,
            ship=ship,
            sigma_c=req.sigma_c,
            sigma_f=req.sigma_f,
            mu=req.mu,
            strict=req.strict,
        )
    except IceDomainError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return IceResistanceResponse(
        status="ok",
        **result,
    ).model_dump()


def create_app() -> FastAPI:
    app = FastAPI(
        title="TensorPhysics Ship Ice Resistance (SIR) Service",
        version="1.0.0",
        description="Lindqvist (1989) level-ice resistance model with component "
                    "breakdown, domain validation, and sensitivity-ready parameters.",
    )
    app.include_router(router)
    return app


app = create_app()
