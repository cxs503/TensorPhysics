"""Programmatic ingestion of the campaign-9047 uncertainty artifacts.

Every input uncertainty of the ice-navigation chain is *read* from a 9047
artifact file (JSON) whose path and ``sha256`` are registered in the
:class:`ArtifactRegistry`.  No uncertainty value is hard-coded in the
propagation layer: the registry is the single source of truth, and the static
scanner (:mod:`tensorphysics.ice_accuracy_budget.scanner`) rejects any report
that contains a figure not present in the registry.

Artifact layout (contract, see ``interface_contract`` in the report):

.. code-block:: json

    {
      "artifact_id": "n03_ice_property_uncertainty",
      "source_mission": 9867,
      "source_node": "p367seed-n06-ice-property-uncertainty",
      "uncertainty_inputs": [
        {
          "name": "sigma_b",
          "unit": "MPa",
          "distribution": "weibull_min",
          "params": {"c": 3.032, "scale": 0.7835},
          "mean": 0.7, "cov": 0.36, "nominal": 0.7,
          "7025": 0.2331, "p97_5": 1.205,
          "source": "Timco & Weeks (2010) Tab.4"
        }
      ]
    }

The ``sha256`` of every artifact is computed at registration time and
re-verified on every load (``load_artifact`` raises if the file has drifted).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

#: Default location of the 9047 reference artifacts (relative to repo root).
DEFAULT_ARTIFACT_DIR = pathlib.Path("artifacts") / "ice_accuracy_budget"


@dataclass(frozen=True)
class UncertaintyInput:
    """One uncertain input of the chain, with its 9047-artifact provenance."""

    name: str
    stage: str  # "resistance" | "propulsion" | "speed" | "cii"
    distribution: str  # "lognormal" | "weibull_min" | "beta" | "uniform" | "normal"
    params: Dict[str, float]  # distribution parameters
    mean: float
    cov: float  # coefficient of variation
    nominal: float
    unit: str = ""
    artifact_id: str = ""
    source: str = ""
    p2_5: Optional[float] = None
    p97_5: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "stage": self.stage,
            "distribution": self.distribution,
            "params": dict(self.params),
            "mean": self.mean,
            "cov": self.cov,
            "nominal": self.nominal,
            "unit": self.unit,
            "artifact_id": self.artifact_id,
            "source": self.source,
            "p2_5": self.p2_5,
            "p97_5": self.p97_5,
        }


@dataclass
class ArtifactRegistry:
    """Registry of 9047 artifacts: path + sha256 + extracted uncertainty."""

    #: artifact_id -> (path, sha256)
    _paths: Dict[str, pathlib.Path] = field(default_factory=dict)
    _sha256: Dict[str, str] = field(default_factory=dict)
    #: artifact_id -> list[UncertaintyInput]
    _inputs: Dict[str, List[UncertaintyInput]] = field(default_factory=dict)
    #: artifact_id -> raw JSON (for the scanner)
    _raw: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def register(
        self,
        artifact_id: str,
        path: pathlib.Path,
        *,
        verify_sha256: bool = True,
    ) -> str:
        """Register an artifact file and return its ``sha256``.

        The ``sha256`` is computed from the file content at registration time
        and stored; ``load_artifact`` re-verifies it on every read.
        """
        p = pathlib.Path(path)
        if not p.exists():
            raise FileNotFoundError(f"artifact {artifact_id} not found at {p}")
        digest = _sha256_file(p)
        self._paths[artifact_id] = p
        self._sha256[artifact_id] = digest
        raw = json.loads(p.read_text(encoding="utf-8"))
        self._raw[artifact_id] = raw
        inputs = []
        for item in raw.get("uncertainty_inputs", []):
            inputs.append(
                UncertaintyInput(
                    name=item["name"],
                    stage=item.get("stage", "resistance"),
                    distribution=item["distribution"],
                    params=dict(item.get("params", {})),
                    mean=float(item["mean"]),
                    cov=float(item["cov"]),
                    nominal=float(item.get("nominal", item["mean"])),
                    unit=item.get("unit", ""),
                    artifact_id=artifact_id,
                    source=item.get("source", ""),
                    p2_5=item.get("p2_5"),
                    p97_5=item.get("p97_5"),
                )
            )
        self._inputs[artifact_id] = inputs
        return digest

    def load(self, artifact_id: str) -> List[UncertaintyInput]:
        """Load (and re-verify) the uncertainty inputs of one artifact."""
        if artifact_id not in self._paths:
            raise KeyError(f"artifact {artifact_id} not registered")
        p = self._paths[artifact_id]
        digest = _sha256_file(p)
        if digest != self._sha256[artifact_id]:
            raise RuntimeError(
                f"artifact {artifact_id} sha256 drift: "
                f"registered {self._sha256[artifact_id][:16]}... "
                f"got {digest[:16]}..."
            )
        return list(self._inputs[artifact_id])

    def all_inputs(self) -> List[UncertaintyInput]:
        """All uncertainty inputs across the registered artifacts."""
        out: List[UncertaintyInput] = []
        for aid in self._paths:
            out.extend(self.load(aid))
        return out

    def sha256(self, artifact_id: str) -> str:
        return self._sha256[artifact_id]

    def paths(self) -> Dict[str, str]:
        return {aid: str(p) for aid, p in self._paths.items()}

    def raw(self, artifact_id: str) -> Dict[str, Any]:
        return self._raw[artifact_id]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "artifacts": {
                aid: {
                    "path": str(p),
                    "sha256": self._sha256[aid],
                    "n_inputs": len(self._inputs[aid]),
                }
                for aid, p in self._paths.items()
            },
            "inputs": [u.as_dict() for u in self.all_inputs()],
        }


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def register_artifact(
    registry: ArtifactRegistry,
    artifact_id: str,
    path: pathlib.Path,
) -> str:
    """Convenience wrapper around :meth:`ArtifactRegistry.register`."""
    return registry.register(artifact_id, path)


def load_artifact(
    registry: ArtifactRegistry,
    artifact_id: str,
) -> List[UncertaintyInput]:
    """Convenience wrapper around :meth:`ArtifactRegistry.load`."""
    return registry.load(artifact_id)


def build_default_registry(
    artifact_dir: Optional[pathlib.Path] = None,
) -> ArtifactRegistry:
    """Build the registry from the reference 9047 artifacts on disk.

    The reference artifacts live in ``artifacts/ice_accuracy_budget/`` of the
    worktree (see ``docs/m34708`` for the provenance of each).  When the
    upstream nodes land, the same registry is pointed at their real artifacts
    by changing ``artifact_dir`` -- the adapter layer
    (:mod:`tensorphysics.ice_accuracy_budget.adapter`) is the only place that
    needs to change.
    """
    d = pathlib.Path(artifact_dir or DEFAULT_ARTIFACT_DIR)
    reg = ArtifactRegistry()
    # deterministic order: n03 (property UQ) -> n05 (benchmark) -> n04
    # (reference) -> n07 (momentum) -> n08 (propeller) -> n02 (open-water).
    # Only files that carry ``uncertainty_inputs`` are *input* artifacts;
    # the node's own ``results.json`` (written into the same directory) is
    # not an input and is skipped.
    for fname in sorted(d.glob("*.json")):
        raw = json.loads(fname.read_text(encoding="utf-8"))
        if "uncertainty_inputs" not in raw:
            continue
        aid = fname.stem
        reg.register(aid, fname)
    return reg
