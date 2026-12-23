"""Stiffened web-panel buckling and ultimate strength under ice patch loading.

Campaign node P34153W3-N05: nonlinear FEM calibration surface for the
web-panel (腹板) buckling / flange local buckling / overall panel buckling of
a one-span, three-stiffener web panel under a POLARIS ice-pressure patch.

Modules
-------
geometry
    :class:`StiffenedPanelGeometry` (one span x N stiffeners) and the
    :class:`TStiffener` section properties.
code_rules
    EN 1993-1-5 section-6 patch-loading resistance, the von Karman
    effective-width ultimate strength, the Levy analytic buckling stress and
    the stiffener-flange local-buckling check.
ice_patch_adapter
    Adapter layer for the upstream (P34153W3-N01) ice-load field: converts a
    Kriging-reconstructed pressure payload into a clipped web-panel patch and
    an equivalent uniaxial compressive stress.
panel_model
    :class:`StiffenedPanelModel` -- the web sub-panel FE model (wraps the
    verified :class:`~tensorphysics.plate_buckling.PlateModel`) with
    imperfection, arc-length continuation and failure-mode classification.
analysis
    :func:`run_acceptance` -- the five machine-checkable acceptance gates.
"""

from .geometry import StiffenedPanelGeometry, TStiffener  # noqa: F401
from .code_rules import (  # noqa: F401
    EC3PatchResult,
    VonKarmanResult,
    ec3_1_5_patch_resistance,
    flange_local_buckling,
    levy_buckling_factor,
    levy_critical_stress,
    von_karman_effective_width,
)
from .ice_patch_adapter import (  # noqa: F401
    IcePatchSpec,
    equivalent_compression,
    patch_from_upstream,
)
from .panel_model import PanelResult, StiffenedPanelModel  # noqa: F401
from .analysis import default_geometry, run_acceptance  # noqa: F401

__all__ = [
    "StiffenedPanelGeometry",
    "TStiffener",
    "EC3PatchResult",
    "VonKarmanResult",
    "ec3_1_5_patch_resistance",
    "flange_local_buckling",
    "levy_buckling_factor",
    "levy_critical_stress",
    "von_karman_effective_width",
    "IcePatchSpec",
    "equivalent_compression",
    "patch_from_upstream",
    "PanelResult",
    "StiffenedPanelModel",
    "default_geometry",
    "run_acceptance",
]
