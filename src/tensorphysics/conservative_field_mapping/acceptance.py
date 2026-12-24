"""End-to-end acceptance cases for 3D conservative field mapping.

Three test chains, each with an independent reference:

``case_structured_to_structured``  Hexahedral -> Hexahedral (mismatched grids,
                        e.g., 10^3 -> 11^3). Field: sin(pi*x)*sin(pi*y)*sin(pi*z).
                        Verify conservation error < 1%.

``case_structured_to_unstructured`` Hexahedral -> Tetrahedral (e.g., 10^3 -> 5000 tets).
                        Same field. Verify conservation error < 1%.

``case_unstructured_to_unstructured`` Tetrahedral -> Tetrahedral (different resolutions,
                        e.g., 1000 -> 4000 tets). Same field. Verify conservation error < 1%.

All cases return plain floats/ints so the payload can be dumped to JSON verbatim.
"""
from __future__ import annotations

import numpy as np

from .mesh import HexMesh, TetMesh
from .overlap import build_overlap_table
from .remap import (
    RemapResult3D,
    conservation_report,
    l2_error,
    monotonicity_report,
    remap_cell_average,
    remap_p1_nodal,
    symmetry_roundtrip,
)

__all__ = [
    "run_acceptance",
    "case_structured_to_structured",
    "case_structured_to_unstructured",
    "case_unstructured_to_unstructured",
]


def _exact_integral_sin_pi_cube() -> float:
    """Exact integral of sin(pi*x)*sin(pi*y)*sin(pi*z) over [0,1]^3.
    
    int_0^1 sin(pi*x) dx = 2/pi
    So int_0^1 int_0^1 int_0^1 sin(pi*x)*sin(pi*y)*sin(pi*z) dx dy dz = (2/pi)^3
    """
    return float((2.0 / np.pi) ** 3)


def _make_field_sin_pi(centroids: np.ndarray) -> np.ndarray:
    """Compute sin(pi*x)*sin(pi*y)*sin(pi*z) at given centroids."""
    return (
        np.sin(np.pi * centroids[:, 0]) *
        np.sin(np.pi * centroids[:, 1]) *
        np.sin(np.pi * centroids[:, 2])
    )


# ---------------------------------------------------------------------------
# Case A: Structured -> Structured (hex -> hex, mismatched grids)
# ---------------------------------------------------------------------------
def case_structured_to_structured(
    n_src: int = 10,
    n_tgt: int = 11,
) -> dict:
    """Hexahedral -> Hexahedral conservative mapping with mismatched grids.
    
    Source: 10^3 hex grid on [0,1]^3
    Target: 11^3 hex grid on [0,1]^3
    Field: sin(pi*x)*sin(pi*y)*sin(pi*z)
    """
    src = HexMesh.uniform_grid((n_src, n_src, n_src), domain=(0, 0, 0, 1, 1, 1))
    tgt = HexMesh.uniform_grid((n_tgt, n_tgt, n_tgt), domain=(0, 0, 0, 1, 1, 1))
    
    geom_src = src.validate(expected_volume=1.0)
    geom_tgt = tgt.validate(expected_volume=1.0)
    
    table = build_overlap_table(src, tgt)
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    exact_integral = _exact_integral_sin_pi_cube()
    src_integral = float(phi @ src.volumes())
    
    # Average mode (conservative baseline)
    res_avg = remap_cell_average(table, phi)
    cr_avg = conservation_report(res_avg)
    
    # Bounded mode
    res_bnd = remap_p1_nodal(table, phi, mode="bounded")
    cr_bnd = conservation_report(res_bnd)
    mr_bnd = monotonicity_report(table, phi, res_bnd)
    
    # L2 error against exact field evaluated at target centroids
    tgt_centroids = tgt.centroids()
    phi_exact_tgt = _make_field_sin_pi(tgt_centroids)
    er_avg = l2_error(table, res_avg.phi, phi_exact_tgt)
    er_bnd = l2_error(table, res_bnd.phi, phi_exact_tgt)
    
    return {
        "case": "structured_to_structured",
        "description": f"Hex {n_src}^3 -> Hex {n_tgt}^3 on [0,1]^3",
        "geometry": {"source": geom_src, "target": geom_tgt},
        "overlap": {
            "total_overlap": table.total_overlap,
            "src_volume": float(src.volumes().sum()),
            "tgt_volume": float(tgt.volumes().sum()),
            "coverage_fraction_mean": float(table.coverage_fraction().mean()),
        },
        "field": {
            "name": "sin(pi*x)*sin(pi*y)*sin(pi*z)",
            "exact_integral": exact_integral,
            "source_integral": src_integral,
        },
        "average": {
            "conservation_rel_defect": cr_avg["rel_defect"],
            "target_integral": cr_avg["target_integral"],
            "l2_rel": er_avg["l2_rel"],
        },
        "bounded": {
            "conservation_rel_defect": cr_bnd["rel_defect"],
            "target_integral": cr_bnd["target_integral"],
            "l2_rel": er_bnd["l2_rel"],
            "monotonicity": {
                "overshoot": mr_bnd["overshoot"],
                "undershoot": mr_bnd["undershoot"],
            },
            "repair": res_bnd.repair.get("repair", {}),
        },
    }


# ---------------------------------------------------------------------------
# Case B: Structured -> Unstructured (hex -> tet)
# ---------------------------------------------------------------------------
def case_structured_to_unstructured(
    n_src: int = 10,
    n_tgt_points: int = 5000,
    seed: int = 42,
) -> dict:
    """Hexahedral -> Tetrahedral conservative mapping.
    
    Source: 10^3 hex grid on [0,1]^3
    Target: 5000 random points Delaunay tetrahedralized on [0,1]^3
    Field: sin(pi*x)*sin(pi*y)*sin(pi*z)
    """
    src = HexMesh.uniform_grid((n_src, n_src, n_src), domain=(0, 0, 0, 1, 1, 1))
    tgt = TetMesh.random_points(n_tgt_points, domain=(0, 0, 0, 1, 1, 1), seed=seed)
    
    geom_src = src.validate(expected_volume=1.0)
    geom_tgt = tgt.validate(expected_volume=1.0)
    
    table = build_overlap_table(src, tgt)
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    exact_integral = _exact_integral_sin_pi_cube()
    src_integral = float(phi @ src.volumes())
    
    # Average mode
    res_avg = remap_cell_average(table, phi)
    cr_avg = conservation_report(res_avg)
    
    # Bounded mode
    res_bnd = remap_p1_nodal(table, phi, mode="bounded")
    cr_bnd = conservation_report(res_bnd)
    mr_bnd = monotonicity_report(table, phi, res_bnd)
    
    # L2 error
    tgt_centroids = tgt.centroids()
    phi_exact_tgt = _make_field_sin_pi(tgt_centroids)
    er_avg = l2_error(table, res_avg.phi, phi_exact_tgt)
    er_bnd = l2_error(table, res_bnd.phi, phi_exact_tgt)
    
    return {
        "case": "structured_to_unstructured",
        "description": f"Hex {n_src}^3 -> Tet {n_tgt_points} points on [0,1]^3",
        "geometry": {"source": geom_src, "target": geom_tgt},
        "overlap": {
            "total_overlap": table.total_overlap,
            "src_volume": float(src.volumes().sum()),
            "tgt_volume": float(tgt.volumes().sum()),
            "coverage_fraction_mean": float(table.coverage_fraction().mean()),
        },
        "field": {
            "name": "sin(pi*x)*sin(pi*y)*sin(pi*z)",
            "exact_integral": exact_integral,
            "source_integral": src_integral,
        },
        "average": {
            "conservation_rel_defect": cr_avg["rel_defect"],
            "target_integral": cr_avg["target_integral"],
            "l2_rel": er_avg["l2_rel"],
        },
        "bounded": {
            "conservation_rel_defect": cr_bnd["rel_defect"],
            "target_integral": cr_bnd["target_integral"],
            "l2_rel": er_bnd["l2_rel"],
            "monotonicity": {
                "overshoot": mr_bnd["overshoot"],
                "undershoot": mr_bnd["undershoot"],
            },
            "repair": res_bnd.repair.get("repair", {}),
        },
    }


# ---------------------------------------------------------------------------
# Case C: Unstructured -> Unstructured (tet -> tet, different resolutions)
# ---------------------------------------------------------------------------
def case_unstructured_to_unstructured(
    n_src_points: int = 1000,
    n_tgt_points: int = 4000,
    seed_src: int = 42,
    seed_tgt: int = 123,
) -> dict:
    """Tetrahedral -> Tetrahedral conservative mapping with different resolutions.
    
    Source: 1000 random points Delaunay tetrahedralized on [0,1]^3
    Target: 4000 random points Delaunay tetrahedralized on [0,1]^3
    Field: sin(pi*x)*sin(pi*y)*sin(pi*z)
    """
    src = TetMesh.random_points(n_src_points, domain=(0, 0, 0, 1, 1, 1), seed=seed_src)
    tgt = TetMesh.random_points(n_tgt_points, domain=(0, 0, 0, 1, 1, 1), seed=seed_tgt)
    
    geom_src = src.validate(expected_volume=1.0)
    geom_tgt = tgt.validate(expected_volume=1.0)
    
    table = build_overlap_table(src, tgt)
    
    src_centroids = src.centroids()
    phi = _make_field_sin_pi(src_centroids)
    exact_integral = _exact_integral_sin_pi_cube()
    src_integral = float(phi @ src.volumes())
    
    # Average mode
    res_avg = remap_cell_average(table, phi)
    cr_avg = conservation_report(res_avg)
    
    # Bounded mode
    res_bnd = remap_p1_nodal(table, phi, mode="bounded")
    cr_bnd = conservation_report(res_bnd)
    mr_bnd = monotonicity_report(table, phi, res_bnd)
    
    # L2 error
    tgt_centroids = tgt.centroids()
    phi_exact_tgt = _make_field_sin_pi(tgt_centroids)
    er_avg = l2_error(table, res_avg.phi, phi_exact_tgt)
    er_bnd = l2_error(table, res_bnd.phi, phi_exact_tgt)
    
    return {
        "case": "unstructured_to_unstructured",
        "description": f"Tet {n_src_points} -> Tet {n_tgt_points} points on [0,1]^3",
        "geometry": {"source": geom_src, "target": geom_tgt},
        "overlap": {
            "total_overlap": table.total_overlap,
            "src_volume": float(src.volumes().sum()),
            "tgt_volume": float(tgt.volumes().sum()),
            "coverage_fraction_mean": float(table.coverage_fraction().mean()),
        },
        "field": {
            "name": "sin(pi*x)*sin(pi*y)*sin(pi*z)",
            "exact_integral": exact_integral,
            "source_integral": src_integral,
        },
        "average": {
            "conservation_rel_defect": cr_avg["rel_defect"],
            "target_integral": cr_avg["target_integral"],
            "l2_rel": er_avg["l2_rel"],
        },
        "bounded": {
            "conservation_rel_defect": cr_bnd["rel_defect"],
            "target_integral": cr_bnd["target_integral"],
            "l2_rel": er_bnd["l2_rel"],
            "monotonicity": {
                "overshoot": mr_bnd["overshoot"],
                "undershoot": mr_bnd["undershoot"],
            },
            "repair": res_bnd.repair.get("repair", {}),
        },
    }


# ---------------------------------------------------------------------------
# Acceptance suite runner
# ---------------------------------------------------------------------------
def run_acceptance(quick: bool = False) -> dict:
    """Run all acceptance cases and return results."""
    results = {}
    criteria = []
    
    # Case A: Structured -> Structured
    if quick:
        case_a = case_structured_to_structured(n_src=5, n_tgt=6)
    else:
        case_a = case_structured_to_structured()
    results["case_a"] = case_a
    criteria.append({
        "id": "A_conservation",
        "description": "Structured->Structured conservation error < 1%",
        "pass": case_a["average"]["conservation_rel_defect"] < 0.01,
        "value": case_a["average"]["conservation_rel_defect"],
    })
    criteria.append({
        "id": "A_l2",
        "description": "Structured->Structured L2 error < 5%",
        "pass": case_a["average"]["l2_rel"] < 0.05,
        "value": case_a["average"]["l2_rel"],
    })
    
    # Case B: Structured -> Unstructured
    if quick:
        case_b = case_structured_to_unstructured(n_src=5, n_tgt_points=1000)
    else:
        case_b = case_structured_to_unstructured()
    results["case_b"] = case_b
    criteria.append({
        "id": "B_conservation",
        "description": "Structured->Unstructured conservation error < 1%",
        "pass": case_b["average"]["conservation_rel_defect"] < 0.01,
        "value": case_b["average"]["conservation_rel_defect"],
    })
    criteria.append({
        "id": "B_l2",
        "description": "Structured->Unstructured L2 error < 5%",
        "pass": case_b["average"]["l2_rel"] < 0.05,
        "value": case_b["average"]["l2_rel"],
    })
    
    # Case C: Unstructured -> Unstructured
    if quick:
        case_c = case_unstructured_to_unstructured(n_src_points=500, n_tgt_points=1000)
    else:
        case_c = case_unstructured_to_unstructured()
    results["case_c"] = case_c
    criteria.append({
        "id": "C_conservation",
        "description": "Unstructured->Unstructured conservation error < 1%",
        "pass": case_c["average"]["conservation_rel_defect"] < 0.01,
        "value": case_c["average"]["conservation_rel_defect"],
    })
    criteria.append({
        "id": "C_l2",
        "description": "Unstructured->Unstructured L2 error < 5%",
        "pass": case_c["average"]["l2_rel"] < 0.05,
        "value": case_c["average"]["l2_rel"],
    })
    
    all_pass = all(c["pass"] for c in criteria)
    
    return {
        "all_pass": all_pass,
        "n_cases": 3,
        "n_criteria": len(criteria),
        "n_pass": sum(1 for c in criteria if c["pass"]),
        "n_fail": sum(1 for c in criteria if not c["pass"]),
        "criteria": criteria,
        "results": results,
    }
