#!/usr/bin/env python3
"""Run a same-input deterministic repeat for TP-POISEUILLE-CHANNEL."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorphysics.cross_solver_attribution.lbm import lbm_poiseuille  # noqa: E402


def main() -> int:
    results_path = BENCH_DIR / "results.json"
    verdict_path = BENCH_DIR / "verdict.json"
    repeat_path = BENCH_DIR / "repeat_check.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    params = results["params"]

    started = time.perf_counter()
    repeat = lbm_poiseuille(
        nx=params["nx"],
        ny=params["ny"],
        tau=params["tau"],
        force=params["force"],
        max_steps=params["max_steps"],
        tol=params["tol"],
    )
    elapsed = time.perf_counter() - started

    official_peak = results["got"]["peak_velocity_u_max"]
    official_profile = results["profile"]["numeric"]
    checks = {
        "mission_id": 33330,
        "round": 1,
        "purpose": "Same-input deterministic repeat of the primary benchmark; does not alter the official result.",
        "command": results["repro_cmd"],
        "official_peak": official_peak,
        "repeat_peak": repeat["peak_numeric"],
        "absolute_peak_difference": abs(repeat["peak_numeric"] - official_peak),
        "official_steps": results["solver"]["steps"],
        "repeat_steps": repeat["steps"],
        "max_profile_difference": max(abs(a - b) for a, b in zip(repeat["profile"], official_profile)),
        "repeat_elapsed_seconds": elapsed,
        "identical": (
            repeat["peak_numeric"] == official_peak
            and repeat["steps"] == results["solver"]["steps"]
            and repeat["profile"] == official_profile
        ),
    }
    repeat_path.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")

    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    artifact = "benchmarks/TP-POISEUILLE-CHANNEL/repeat_check.json"
    if artifact not in verdict["artifacts"]:
        verdict["artifacts"].append(artifact)
    verdict_path.write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(checks, indent=2))
    return 0 if checks["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
