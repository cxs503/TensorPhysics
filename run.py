#!/usr/bin/env python3
"""One-command reproduction of the error-band registry pipeline (m34267).

Usage::

    python3 run.py [--limit N] [--out DIR]

Pulls ``tensor_reports`` rows straight from PostgreSQL, extracts error
evidence, builds the error-band registry, runs the fail-closed selector, the
back-calibration (band coverage / temporal holdout / two negative controls)
and the zero-manual-transcription audit, then writes:

* ``results.json``   -- every acceptance-criterion number (machine-computed)
* ``registry.json``  -- the full error-band registry
* ``evidence.json``  -- every evidence row with report_id + paragraph anchor
* ``figures/*.png``  -- the report figures

All numbers are SQL-sourced; nothing is hand-typed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tensorphysics.error_band_registry.pipeline import run_pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=6000,
                    help="max reports to scan (default 6000)")
    ap.add_argument("--out", type=str, default="artifacts/m34267",
                    help="output directory")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = run_pipeline(report_limit=args.limit, out_dir=out)

    # summary to stdout
    print("=" * 60)
    print("ERROR-BAND REGISTRY + FAIL-CLOSED SELECTION (m34267)")
    print("=" * 60)
    print(f"reports scanned      : {res.stats['reports_scanned']}")
    print(f"reports w/ evidence  : {res.stats['reports_with_evidence']}")
    print(f"evidence rows        : {res.stats['evidence_rows']}")
    print(f"method families      : {res.stats['method_families']}")
    print(f"routable families    : {res.stats['routable_families']}")
    print(f"AC1 spot check       : {res.stats['ac1']}")
    cal = res.calibration.to_dict()
    print(f"AC3 coverage         : {cal['coverage']:.4f} "
          f"(temporal {cal['temporal_coverage']:.4f}, "
          f"target {cal['coverage_target']:.0f}%)")
    print(f"AC4 out-of-bound     : {cal['out_of_bound_rejected']}/"
          f"{cal['out_of_bound_total']} rejected, "
          f"{cal['extrapolations']} extrapolations")
    print(f"AC5 negative controls: narrow={cal['nc_narrow_band']} "
          f"expand={cal['nc_expand_domain']}")
    print(f"AC6 audit            : {res.audit.to_dict()}")
    print(f"\noutputs -> {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
