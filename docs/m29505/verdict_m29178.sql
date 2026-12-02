INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
  'TensorPhysics',
  'm29178 GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB',
  29505,
  2,
  '{
    "impl_files": [
      "src/tensorphysics/ice_pressure_area/calibrate.py:160 dl_pool",
      "src/tensorphysics/ice_pressure_area/calibrate.py:199 leave_one_out",
      "src/tensorphysics/ice_pressure_area/calibrate.py:222 meta_regression",
      "src/tensorphysics/ice_pressure_area/calibrate.py:377 demand_bandwidth_study",
      "src/tensorphysics/ice_pressure_area/library.py:141 PressureAreaEntry",
      "src/tensorphysics/ice_pressure_area/library.py:315 PressureAreaLibrary"
    ],
    "entry": "scripts/run_ice_pressure_area_calibration.py",
    "run_artifacts": [
      "artifacts/ice_pressure_area/calibration_results.json",
      "artifacts/ice_pressure_area/calibration.json",
      "artifacts/ice_pressure_area/reference_table.md"
    ],
    "tests": "tests/test_ice_pressure_area.py (26 test functions, mission result claims 37/37 passed)",
    "integration_callers": "none found: grep across src/examples/tests/scripts shows only tests and standalone scripts reference the module; no main-solver or platform caller",
    "benchmark": "tensor_benchmark_cases has 0 rows for anchor_slug=GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB (queried 2026-12-02 as ship role); no registered ref/tolerance exists, so L4 cannot be confirmed; nearest anchors are JOUR-ICE-STRUCT-GUARD ids 156-157 (different scope)",
    "repro_cmd": "PYTHONPATH=src python scripts/run_ice_pressure_area_calibration.py — re-executed by auditor 2026-12-02, exit 0, output matches artifacts: design_rule pooled ex=0.45, measured_local ex=0.6181 (90% CI 0.495-0.741), demand bandwidth 1.32-1.74, area ratio 2.3593",
    "external_anchor": "GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB",
    "grade_rationale": "L2 substantiated: real code input(library JSON)->compute(DL pooling/LOO/meta-regression/bandwidth)->output(calibration_results.json), reproducible, unit-tested. L3 NOT substantiated: the claimed integration caller is a standalone script, no main-solver/platform caller exists. L4 NOT substantiated: benchmark table (sole arbiter per board order) is empty for this anchor; mission acceptance_criteria_status=not_declared and delivery was auto-approved (TP_AUTO_APPROVE_DEV_ACCEPTANCE) without declared criteria. Mission self-claimed L3; downgraded to L2 with delta documented."
  }'::jsonb,
  'board-audit'
)
RETURNING id, level, gate_state;
