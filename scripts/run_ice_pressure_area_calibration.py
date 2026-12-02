#!/usr/bin/env python3
"""Integration caller for GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB.

This script acts as the 'main solver / platform side' caller: it loads the
parameter library, runs the DerSimonian-Laird calibration per stratum,
performs the demand-bandwidth study, and writes the results to
``artifacts/ice_pressure_area/calibration_results.json``.

Usage
-----
    PYTHONPATH=src python scripts/run_ice_pressure_area_calibration.py

Output
------
    artifacts/ice_pressure_area/calibration_results.json
"""

import json
import sys
from pathlib import Path

# Ensure the repo src is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorphysics.ice_pressure_area.calibrate import (
    demand_bandwidth_study,
    dl_pool,
    estimates_from_library,
    leave_one_out,
    meta_regression,
)
from tensorphysics.ice_pressure_area.library import load_library

DECLARED_BAND = (0.30, 0.70)
MEASURED_BANDWIDTH = (1.32, 1.74)  # ship-structure demand band from the gap


def main() -> int:
    # 1. Load library
    lib = load_library()
    print(f"Loaded {len(lib)} entries from library.")

    # 2. Get strata
    strata = sorted(set(e.stratum for e in lib))
    print(f"Strata: {strata}")

    results = {
        "library_entries": len(lib),
        "strata": strata,
        "pooled": {},
        "leave_one_out": {},
        "meta_regression": {},
        "demand_bandwidth": {},
    }

    for stratum in strata:
        print(f"\n--- Stratum: {stratum} ---")
        try:
            estimates = estimates_from_library(lib, stratum)
            print(f"  Estimates: {len(estimates)}")
            if not estimates:
                continue

            # Pool
            pooled = dl_pool(estimates)
            results["pooled"][stratum] = pooled
            print(f"  Pooled ex: {pooled['ex_pooled']:.4f} (90% CI: {pooled['ci90']})")
            print(f"  Heterogeneity: {pooled['heterogeneity']} (I2={pooled['I2_pct']:.1f}%)")

            # Leave-one-out
            loo = leave_one_out(estimates)
            if loo:
                results["leave_one_out"][stratum] = loo

            # Meta-regression
            from tensorphysics.ice_pressure_area.calibrate import covariate_matrix
            covs = covariate_matrix(lib, stratum)
            mr = meta_regression(estimates, covs)
            results["meta_regression"][stratum] = mr
            print(f"  Meta-regression coefficients: {mr['coefficients']}")
            print(f"  Dropped covariates: {mr['dropped']}")

        except Exception as e:
            print(f"  ERROR: {e}")
            results["pooled"][stratum] = {"error": str(e)}

    # 3. Demand bandwidth study
    calibrated_bands = {
        s: (p["ci90"][0], p["ci90"][1])
        for s, p in results["pooled"].items()
        if "error" not in p
    }
    bw_study = demand_bandwidth_study(
        declared_band=DECLARED_BAND,
        measured_bandwidth=MEASURED_BANDWIDTH,
        calibrated_bands=calibrated_bands,
    )
    results["demand_bandwidth"] = bw_study
    print(f"\nDemand Bandwidth Study:")
    print(f"  Declared ex band: {DECLARED_BAND}")
    print(f"  Measured bandwidth: {MEASURED_BANDWIDTH}")
    print(f"  Area ratio: {bw_study['area_ratio_used']:.4f}")
    for row in bw_study["rows"]:
        print(f"  {row['stratum']}: ex={row['ex_band']}, width={row['width']:.4f}, narrowing={row['narrowing_factor_vs_declared']:.2f}x")

    # 4. Write artifacts
    artifact_dir = Path(__file__).resolve().parent.parent / "artifacts" / "ice_pressure_area"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "calibration_results.json"
    artifact_path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    print(f"\nArtifacts written to {artifact_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
