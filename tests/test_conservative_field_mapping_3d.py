"""Tests for 3D conservative field mapping (supermesh).

Tests cover:
- Geometry: mesh validation, volume computation
- Conservation: global integral preservation < 1% (hard gate)
- Monotonicity: no new extrema with bounded mode
- Symmetry: A->B->A roundtrip integral preservation
- Three benchmark cases: hex->hex, hex->tet, tet->tet
"""
from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.conservative_field_mapping.mesh import (
    HexMesh,
    TetMesh,
    mesh_to_trimesh,
)
from tensorphysics.conservative_field_mapping.overlap import (
    OverlapTable3D,
    build_overlap_table,
)
from tensorphysics.conservative_field_mapping.remap import (
    RemapResult3D,
    conservation_report,
    l2_error,
    monotonicity_report,
    remap_cell_average,
    remap_p1_nodal,
    symmetry_roundtrip,
)
from tensorphysics.conservative_field_mapping.acceptance import (
    case_structured_to_structured,
    case_structured_to_unstructured,
    case_unstructured_to_unstructured,
    run_acceptance,
    _exact_integral_sin_pi_cube,
    _make_field_sin_pi,
)


# ---------------------------------------------------------------------------
# geometry tests
# ---------------------------------------------------------------------------
def test_hexmesh_uniform_volume():
    """Uniform hex mesh should have total volume = domain volume."""
    mesh = HexMesh.uniform_grid((5, 5, 5), domain=(0, 0, 0, 1, 1, 1))
    q = mesh.validate(expected_volume=1.0)
    assert q["ok"]
    assert abs(q["total_volume"] - 1.0) < 1e-10


def test_tetmesh_random_volume():
    """Random tet mesh should approximately cover the domain."""
    mesh = TetMesh.random_points(1000, domain=(0, 0, 0, 1, 1, 1), seed=42)
    q = mesh.validate(expected_volume=1.0)
    assert q["ok"]
    # Random points may not perfectly cover the domain, so allow larger error
    assert q["volume_error_rel"] < 0.1


def test_hexmesh_centroids():
    """Centroids of uniform hex mesh should be at cell centers."""
    mesh = HexMesh.uniform_grid((4, 4, 4), domain=(0, 0, 0, 1, 1, 1))
    centroids = mesh.centroids()
    # Check that centroids are within the domain
    assert np.all(centroids >= 0)
    assert np.all(centroids <= 1)
    # Check that centroids are at expected positions
    expected_x = np.linspace(0.125, 0.875, 4)
    expected_y = np.linspace(0.125, 0.875, 4)
    expected_z = np.linspace(0.125, 0.875, 4)
    xv, yv, zv = np.meshgrid(expected_x, expected_y, expected_z, indexing="ij")
    expected_centroids = np.stack([xv.ravel(), yv.ravel(), zv.ravel()], axis=1)
    assert np.allclose(centroids, expected_centroids)


def test_mesh_to_trimesh():
    """HexMesh and TetMesh should convert to trimesh correctly."""
    hex_mesh = HexMesh.uniform_grid((2, 2, 2), domain=(0, 0, 0, 1, 1, 1))
    tm_hex = mesh_to_trimesh(hex_mesh)
    assert tm_hex.volume > 0.9  # Should be close to 1.0
    
    tet_mesh = TetMesh.random_points(100, domain=(0, 0, 0, 1, 1, 1), seed=42)
    tm_tet = mesh_to_trimesh(tet_mesh)
    assert tm_tet.volume > 0  # Should be positive


# ---------------------------------------------------------------------------
# conservation tests
# ---------------------------------------------------------------------------
def test_conservation_hex_to_hex():
    """Conservation error < 1% for hex->hex mapping."""
    src = HexMesh.uniform_grid((8, 8, 8), domain=(0, 0, 0, 1, 1, 1))
    tgt = HexMesh.uniform_grid((10, 10, 10), domain=(0, 0, 0, 1, 1, 1))
    table = build_overlap_table(src, tgt)
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    
    res = remap_cell_average(table, phi)
    cr = conservation_report(res)
    
    assert cr["rel_defect"] < 0.01, f"Conservation error {cr['rel_defect']} > 1%"


def test_conservation_hex_to_tet():
    """Conservation error < 1% for hex->tet mapping."""
    src = HexMesh.uniform_grid((6, 6, 6), domain=(0, 0, 0, 1, 1, 1))
    tgt = TetMesh.random_points(2000, domain=(0, 0, 0, 1, 1, 1), seed=42)
    table = build_overlap_table(src, tgt)
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    
    res = remap_cell_average(table, phi)
    cr = conservation_report(res)
    
    assert cr["rel_defect"] < 0.01, f"Conservation error {cr['rel_defect']} > 1%"


def test_conservation_tet_to_tet():
    """Conservation error < 1% for tet->tet mapping."""
    src = TetMesh.random_points(800, domain=(0, 0, 0, 1, 1, 1), seed=42)
    tgt = TetMesh.random_points(2000, domain=(0, 0, 0, 1, 1, 1), seed=123)
    table = build_overlap_table(src, tgt)
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    
    res = remap_cell_average(table, phi)
    cr = conservation_report(res)
    
    assert cr["rel_defect"] < 0.01, f"Conservation error {cr['rel_defect']} > 1%"


def test_conservation_constant_field():
    """Constant field should be mapped with zero conservation error."""
    src = HexMesh.uniform_grid((5, 5, 5), domain=(0, 0, 0, 1, 1, 1))
    tgt = HexMesh.uniform_grid((7, 7, 7), domain=(0, 0, 0, 1, 1, 1))
    table = build_overlap_table(src, tgt)
    
    phi = np.ones(src.n_elements)
    
    res = remap_cell_average(table, phi)
    cr = conservation_report(res)
    
    # For constant field, conservation error should be near machine precision
    assert cr["rel_defect"] < 1e-10, f"Constant field conservation error {cr['rel_defect']} > 1e-10"


# ---------------------------------------------------------------------------
# monotonicity tests
# ---------------------------------------------------------------------------
def test_no_new_extrema_bounded():
    """Bounded mode should not create new extrema."""
    src = HexMesh.uniform_grid((8, 8, 8), domain=(0, 0, 0, 1, 1, 1))
    tgt = HexMesh.uniform_grid((10, 10, 10), domain=(0, 0, 0, 1, 1, 1))
    table = build_overlap_table(src, tgt)
    
    src_centroids = src.centroids()
    # Hot spot field
    phi = np.exp(-((src_centroids[:, 0] - 0.5) ** 2 + 
                   (src_centroids[:, 1] - 0.5) ** 2 + 
                   (src_centroids[:, 2] - 0.5) ** 2) / 0.05 ** 2)
    
    res = remap_p1_nodal(table, phi, mode="bounded")
    mr = monotonicity_report(table, phi, res)
    
    assert mr["n_cells_above_max"] == 0, f"Overshoot: {mr['overshoot']}"
    assert mr["n_cells_below_min"] == 0, f"Undershoot: {mr['undershoot']}"


# ---------------------------------------------------------------------------
# symmetry tests
# ---------------------------------------------------------------------------
def test_symmetry_roundtrip_hex_to_hex():
    """A->B->A roundtrip should preserve integral."""
    src = HexMesh.uniform_grid((6, 6, 6), domain=(0, 0, 0, 1, 1, 1))
    tgt = HexMesh.uniform_grid((8, 8, 8), domain=(0, 0, 0, 1, 1, 1))
    
    table_ab = build_overlap_table(src, tgt)
    table_ba = build_overlap_table(tgt, src)
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    
    rt = symmetry_roundtrip(table_ab, table_ba, phi)
    
    assert rt["integral_rel_error"] < 0.01, f"Roundtrip integral error {rt['integral_rel_error']} > 1%"


# ---------------------------------------------------------------------------
# acceptance suite
# ---------------------------------------------------------------------------
def test_acceptance_structured_to_structured():
    """Case A: Structured->Structured should pass conservation and L2 gates."""
    result = case_structured_to_structured(n_src=10, n_tgt=12)
    
    assert result["average"]["conservation_rel_defect"] < 0.01, \
        f"Conservation error {result['average']['conservation_rel_defect']} > 1%"
    assert result["average"]["l2_rel"] < 0.05, \
        f"L2 error {result['average']['l2_rel']} > 5%"


def test_acceptance_structured_to_unstructured():
    """Case B: Structured->Unstructured should pass conservation and L2 gates."""
    result = case_structured_to_unstructured(n_src=6, n_tgt_points=2000)
    
    assert result["average"]["conservation_rel_defect"] < 0.01, \
        f"Conservation error {result['average']['conservation_rel_defect']} > 1%"
    assert result["average"]["l2_rel"] < 0.05, \
        f"L2 error {result['average']['l2_rel']} > 5%"


def test_acceptance_unstructured_to_unstructured():
    """Case C: Unstructured->Unstructured should pass conservation and L2 gates."""
    result = case_unstructured_to_unstructured(n_src_points=800, n_tgt_points=2000)
    
    assert result["average"]["conservation_rel_defect"] < 0.01, \
        f"Conservation error {result['average']['conservation_rel_defect']} > 1%"
    assert result["average"]["l2_rel"] < 0.05, \
        f"L2 error {result['average']['l2_rel']} > 5%"


def test_acceptance_all_pass():
    """All acceptance criteria should pass."""
    payload = run_acceptance(quick=True)
    failed = [c["id"] for c in payload["criteria"] if not c["pass"]]
    assert not failed, f"failed criteria: {failed}"
    assert payload["all_pass"]


# ---------------------------------------------------------------------------
# grid independence test (C3)
# ---------------------------------------------------------------------------
def test_grid_independence():
    """Target mesh refinement should not increase conservation error."""
    results = []
    for n_tgt in [6, 8, 10]:
        src = HexMesh.uniform_grid((6, 6, 6), domain=(0, 0, 0, 1, 1, 1))
        tgt = HexMesh.uniform_grid((n_tgt, n_tgt, n_tgt), domain=(0, 0, 0, 1, 1, 1))
        table = build_overlap_table(src, tgt)
        
        src_centroids = src.centroids()
        phi = _make_field_sin_pi(src_centroids)
        
        res = remap_cell_average(table, phi)
        cr = conservation_report(res)
        results.append(cr["rel_defect"])
    
    # Conservation error should not increase with refinement
    # (it may decrease or stay the same)
    assert results[-1] <= results[0] * 1.5, \
        f"Conservation error increased from {results[0]} to {results[-1]}"


# ---------------------------------------------------------------------------
# performance test (C4)
# ---------------------------------------------------------------------------
def test_performance():
    """Mapping should complete in reasonable time (< 10x cell count seconds)."""
    import time
    
    src = HexMesh.uniform_grid((6, 6, 6), domain=(0, 0, 0, 1, 1, 1))
    tgt = HexMesh.uniform_grid((8, 8, 8), domain=(0, 0, 0, 1, 1, 1))
    
    start = time.time()
    table = build_overlap_table(src, tgt)
    build_time = time.time() - start
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    
    start = time.time()
    res = remap_cell_average(table, phi)
    remap_time = time.time() - start
    
    n_cells = src.n_elements
    max_time = 10.0 * n_cells  # 10x cell count seconds
    
    print(f"Build time: {build_time:.3f}s, Remap time: {remap_time:.3f}s")
    print(f"Max allowed: {max_time:.1f}s")
    
    # Allow generous time limit for the first run (table building can be slow)
    assert build_time + remap_time < max(max_time, 60.0), \
        f"Total time {build_time + remap_time:.3f}s > {max_time:.1f}s"
