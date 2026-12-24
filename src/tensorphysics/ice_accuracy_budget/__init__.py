"""Ice-navigation end-to-end accuracy budget (campaign 9047, node n10).

Chain: ``R_ice`` (Lindqvist icebreaking + submerged / n05 concentration
response) -> ``R_total`` (open-water + ice) -> ``V_ice`` (resistance-thrust
power balance) -> ``CII`` (carbon-intensity classification).

The module propagates the *scattered* uncertainties of the ten campaign-9047
nodes along this chain into a single end-to-end verdict on the KPI
``ice <= 10 %``.  Two propagation routes are provided and cross-checked:

* first-order delta method (analytic moments via sensitivity derivatives);
* Monte Carlo (``N = 1e6``, paired-sampling variance reduction for the
  limit-consistency arm).

Every input uncertainty is ingested *programmatically* from the 9047
artifacts (path + sha256 registered, no hand-copied numbers); the static
scanner (:mod:`tensorphysics.ice_accuracy_budget.scanner`) rejects any report
that contains an unregistered figure.

Upstream nodes n01/n02/n05/n08/n09 are in flight (contract-parallel mode);
all dependencies on them are narrowed to the explicit adapter layer
:mod:`tensorphysics.ice_accuracy_budget.adapter`, whose inferred interface
contract is recorded in ``interface_contract`` of the report JSON.
"""

from __future__ import annotations

from .chain import ChainConfig, IceChain, chain_result
from .artifact_ingest import (
    ArtifactRegistry,
    UncertaintyInput,
    load_artifact,
    register_artifact,
    build_default_registry,
)
from .propagate import (
    DeltaResult,
    McResult,
    delta_method,
    monte_carlo,
    cross_check,
)
from .attribution import (
    AttributionTable,
    attribution_table,
    reverse_solution,
)
from .scanner import scan_report, ScannerVerdict
from .adapter import UpstreamAdapter, interface_contract
from .quadrature import quadrature_moments

__all__ = [
    "ChainConfig",
    "IceChain",
    "chain_result",
    "ArtifactRegistry",
    "UncertaintyInput",
    "load_artifact",
    "register_artifact",
    "DeltaResult",
    "McResult",
    "delta_method",
    "monte_carlo",
    "cross_check",
    "AttributionTable",
    "attribution_table",
    "reverse_solution",
    "scan_report",
    "ScannerVerdict",
    "UpstreamAdapter",
    "build_default_registry",
    "interface_contract",
    "quadrature_moments",
]
