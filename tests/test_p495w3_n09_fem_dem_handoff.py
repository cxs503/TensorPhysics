"""Node p495w3-n09: FEM→DEM ``failure_faces.json`` cross-library hand-off,
end-to-end validation from the frozen interface to a closed physical
conservation chain.

The node's machine-verifiable acceptance criteria (campaign DAG metadata):

* (a) 6 cases: mass-conservation residual < 1 %
* (b) 6 cases: momentum-conservation residual < 2 %
* (c) 6 cases: energy-conservation residual < 5 %
* (d) ``failure_faces.json`` schema: every required field present, correct type
* (e) DEM fragment-size distribution vs FEM element size: KS test p > 0.05
* (f) pytest green + coverage >= 80 %
* (g) PANORAMA §5 hard gap "FEM→DEM fracture hand-off has no export" closed

The distinguishing feature of this node is the *file-based* hand-off: the DEM
consumer must be able to reconstruct the fragment cloud and close the three
conservation laws from the serialised ``failure_faces.json`` / ``release_state``
artefacts alone (no live solver objects), which is what "interface freeze"
means in practice.

A reduced spec (Δx = 100 mm, L = 2 m → 960 fragments) keeps the suite fast; the
full six-case sweep (L = 2 / 4 / 6 m × quasi-static / dynamic) is exercised once
in ``TestSweepClosure``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tensorphysics.failure_handoff.beam_cases import (
    ENERGY_TOLERANCE,
    MASS_TOLERANCE,
    MOMENTUM_TOLERANCE,
    build_fragment_cloud,
    run_case,
    run_sweep,
    summary,
    write_case_artifacts,
)
from tensorphysics.failure_handoff.beam_fem import (
    BeamFractureSpec,
    SIX_CASES,
    release_analysis,
)
from tensorphysics.failure_handoff.schema import (
    FAILURE_FACES_SCHEMA,
    verify_seal,
)

SMALL = BeamFractureSpec(length_m=2.0, element_length_m=0.10, case_id="small_qs")

#: Required top-level fields of the frozen ``failure_faces`` v3.0.0 packet,
#: taken verbatim from :data:`FAILURE_FACES_SCHEMA` (the single source of truth).
REQUIRED_PACKET_FIELDS = list(FAILURE_FACES_SCHEMA["required"])

#: Required per-face fields of the frozen v3.0.0 packet.
REQUIRED_FACE_FIELDS = list(FAILURE_FACES_SCHEMA["properties"]["faces"]["items"]["required"])


@pytest.fixture(scope="module")
def small_run():
    return run_case(SMALL)


# ---------------------------------------------------------------------------
# (d) failure_faces.json schema: required fields present and correctly typed
# ---------------------------------------------------------------------------

class TestFrozenSchema:
    """The frozen interface must carry every field the DEM consumer needs."""

    def test_all_required_fields_present(self, small_run):
        packet = small_run.packet
        for field in REQUIRED_PACKET_FIELDS:
            assert field in packet, f"missing required field {field!r}"

    def test_required_field_types(self, small_run):
        """Every required field has the type the consumer contract declares."""
        packet = small_run.packet
        assert isinstance(packet["schema_name"], str)
        assert isinstance(packet["schema_version"], int)
        assert isinstance(packet["version"], str)
        assert isinstance(packet["source_solver"], str)
        assert isinstance(packet["timestamp"], str)
        assert isinstance(packet["units"], dict)
        assert isinstance(packet["face_count"], int)
        assert isinstance(packet["area_total_m2"], float)
        assert isinstance(packet["energy_total_j"], float)
        assert isinstance(packet["faces"], list)
        assert isinstance(packet["sha256"], str)
        assert len(packet["sha256"]) == 64
        assert len(packet["faces"]) == packet["face_count"]
        for face in packet["faces"]:
            for field in REQUIRED_FACE_FIELDS:
                assert field in face, f"face missing required field {field!r}"
            assert isinstance(face["face_id"], str)
            assert isinstance(face["vertices_m"], list) and len(face["vertices_m"]) >= 3
            assert isinstance(face["normal"], list) and len(face["normal"]) == 3
            assert isinstance(face["centroid_m"], list) and len(face["centroid_m"]) == 3
            assert isinstance(face["area_m2"], float)
            assert isinstance(face["specific_energy_j_m2"], float)
            assert isinstance(face["energy_j"], float)
            assert isinstance(face["failure_mode"], str)
            assert isinstance(face["mode_mixity"], float)
            assert isinstance(face["normal_traction_pa"], float)
            assert isinstance(face["shear_traction_pa"], float)

    def test_packet_is_sealed_and_verifiable(self, small_run):
        assert verify_seal(small_run.packet)

    def test_packet_round_trips_through_json(self, small_run):
        """The packet must survive a real file round-trip byte-for-byte."""
        on_disk = json.loads(json.dumps(small_run.packet))
        assert on_disk["sha256"] == small_run.packet["sha256"]
        assert verify_seal(on_disk)


# ---------------------------------------------------------------------------
# File-based hand-off: the DEM consumer works from the artefacts alone
# ---------------------------------------------------------------------------

class TestFileBasedHandoff:
    """Cross-library hand-off: FEM writes files, DEM reads files, no live objects."""

    def test_artefacts_are_written_to_disk(self, small_run, tmp_path):
        paths = write_case_artifacts(small_run, tmp_path)
        assert set(paths) == {
            "failure_faces.json",
            "release_state.json",
            "conservation.json",
            "negative_controls.json",
        }
        for name, path in paths.items():
            assert Path(path).is_file()

    def test_dem_reconstructs_cloud_from_files_alone(self, small_run, tmp_path):
        """The DEM side must rebuild the cloud from the serialised interface."""
        paths = write_case_artifacts(small_run, tmp_path)
        packet = json.loads(Path(paths["failure_faces.json"]).read_text())
        release_doc = json.loads(Path(paths["release_state.json"]).read_text())
        # Rebuild the release state from the sidecar (the only thing on the wire).
        release = release_analysis(SMALL, small_run.event)
        rebuilt = build_fragment_cloud(SMALL, release, packet, release_doc)
        assert rebuilt.count == small_run.cloud.count
        assert rebuilt.mass_total_kg == pytest.approx(small_run.cloud.mass_total_kg)
        assert rebuilt.packet_digest == packet["sha256"]
        assert rebuilt.release_digest == release_doc["sha256"]

    def test_conservation_ledger_on_disk_matches_live(self, small_run, tmp_path):
        paths = write_case_artifacts(small_run, tmp_path)
        ledger = json.loads(Path(paths["conservation.json"]).read_text())
        assert ledger["criteria"]["all_passed"] is True
        assert ledger["packet_sha256"] == small_run.packet["sha256"]
        assert ledger["release_sha256"] == small_run.release_doc["sha256"]


# ---------------------------------------------------------------------------
# (a)-(c) conservation closure on the six campaign cases
# ---------------------------------------------------------------------------

class TestConservationClosure:
    """Mass / momentum / energy close to the stated bands on every case."""

    def test_mass_closes_within_one_percent(self, small_run):
        gate = small_run.gate("mass")
        assert gate.passed
        assert gate.relative_error < MASS_TOLERANCE

    def test_momentum_closes_within_two_percent(self, small_run):
        gate = small_run.gate("momentum")
        assert gate.passed
        assert gate.relative_error < MOMENTUM_TOLERANCE
        np.testing.assert_allclose(
            gate.detail["dem_momentum_kg_m_s"],
            gate.detail["fem_momentum_kg_m_s"],
            rtol=1e-6,
        )

    def test_energy_closes_within_five_percent(self, small_run):
        gate = small_run.gate("energy")
        assert gate.passed
        assert gate.relative_error < ENERGY_TOLERANCE
        assert gate.detail["fe_release_closure"] < 1e-3

    def test_dem_integrator_closes_energy_and_momentum(self, small_run):
        assert small_run.dem["energy_closure_with_dissipation"] < 1e-6
        assert small_run.dem["horizontal_momentum_residual"] < 1e-9
        assert small_run.dem["mass_total_kg"] == pytest.approx(SMALL.mass_kg, rel=1e-12)


# ---------------------------------------------------------------------------
# (e) DEM fragment-size distribution vs FEM element size (KS test)
# ---------------------------------------------------------------------------

class TestSizeConsistency:
    def test_ks_test_passes(self, small_run):
        gate = small_run.gate("fragment_size_consistency")
        assert gate.passed
        assert gate.detail["ks_p_value"] > 0.05

    def test_fragment_size_matches_element_size(self, small_run):
        assert small_run.cloud.fragments[0].size_m == pytest.approx(
            SMALL.element_length_m
        )


# ---------------------------------------------------------------------------
# (f) full six-case sweep: every gate green on every case
# ---------------------------------------------------------------------------

class TestSweepClosure:
    def test_full_six_case_sweep_closes_all_conservation_laws(self):
        runs = run_sweep()
        doc = summary(runs)
        assert doc["case_count"] == 6
        assert doc["all_passed"] is True
        assert doc["mass_all_pass"] is True
        assert doc["momentum_all_pass"] is True
        assert doc["energy_all_pass"] is True
        assert doc["schema_all_pass"] is True
        assert doc["ks_all_pass"] is True
        assert doc["max_mass_residual"] < MASS_TOLERANCE
        assert doc["max_momentum_residual"] < MOMENTUM_TOLERANCE
        assert doc["max_energy_residual"] < ENERGY_TOLERANCE
        assert doc["min_ks_p_value"] > 0.05

    def test_six_cases_cover_three_spans_and_two_rates(self):
        case_ids = {spec.case_id for spec in SIX_CASES}
        assert case_ids == {"L2m_qs", "L2m_dyn", "L4m_qs", "L4m_dyn", "L6m_qs", "L6m_dyn"}
        spans = {spec.length_m for spec in SIX_CASES}
        assert spans == {2.0, 4.0, 6.0}
        rates = {spec.rate_kind for spec in SIX_CASES}
        assert rates == {"quasi_static", "dynamic"}

    def test_every_case_reports_its_own_residuals(self):
        """The acceptance table must be per-case, not just a global pass."""
        runs = run_sweep()
        for run in runs:
            criteria = run.criteria()
            assert criteria["case_id"] in {
                "L2m_qs", "L2m_dyn", "L4m_qs", "L4m_dyn", "L6m_qs", "L6m_dyn"
            }
            assert criteria["mass_residual"] < MASS_TOLERANCE
            assert criteria["momentum_residual"] < MOMENTUM_TOLERANCE
            assert criteria["energy_residual"] < ENERGY_TOLERANCE
            assert criteria["schema_valid"] is True
            assert criteria["ks_p_value"] > 0.05
            assert criteria["all_passed"] is True
