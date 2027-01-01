#!/usr/bin/env python3
"""Diagnose cycle-count disagreement across pinned real Tensor implementations."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

CASES = {
    "constant": [2, 2, 2],
    "monotonic_open": [0, 2],
    "closed_triangle": [0, 1, 0],
    "plateau_triangle": [0, 0, 5, 5, 0, 0],
    "nested_closed": [0, 10, 9, 20, 0],
    "alternating": [0, 3, 0, 3, 0, 3, 0],
    "asymmetric_open": [3, 7, 2, 9, 1, 4],
}
EXPECTED = {
    "constant": [],
    "monotonic_open": [[2.0, 1.0, 0.5]],
    "closed_triangle": [[1.0, 0.5, 1.0]],
    "plateau_triangle": [[5.0, 2.5, 1.0]],
    "nested_closed": [[1.0, 9.5, 1.0], [20.0, 10.0, 1.0]],
    "alternating": [[3.0, 1.5, 3.0]],
}


def load_verified(name, path, expected):
    data = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if blob != expected:
        raise ValueError(f"{name}: source blob mismatch")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"{name}: no module loader")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def normalize(rows):
    groups = defaultdict(float)
    for r, m, n in rows:
        r, m, n = float(r), float(m), float(n)
        if not np.isfinite([r, m, n]).all() or r < 0 or n <= 0:
            raise ValueError("invalid cycle result")
        groups[r, m] += n
    return [[r, m, n] for (r, m), n in sorted(groups.items())]


def evaluate(physics, ice, dem):
    reports = []
    for case, samples in CASES.items():
        x = np.asarray(samples, dtype=float)
        legacy, stack = physics.rainflow_counting(x), physics.rainflow_counting_stack(x)
        variants = {
            "physics_legacy": normalize(zip(legacy.ranges, legacy.means, legacy.counts)),
            "physics_stack": normalize(zip(stack.ranges, stack.means, stack.counts)),
            "physics_ice_chain": normalize((c.range, c.mean, 1.0 if c.is_full else 0.5) for c in ice.rainflow_count(x)),
            "dem_whipping": normalize((c.range, c.mean, c.count) for c in dem.rainflow(x)),
        }
        expected = EXPECTED.get(case)
        reports.append({"case": case, "samples": samples, "analytic_expected": expected,
                        "all_equal": all(v == variants["physics_stack"] for v in variants.values()),
                        "variants": {k: {"range_mean_count": v,
                                         "cycle_weight": sum(row[2] for row in v),
                                         "range_cubed_sum": sum(n * r**3 for r, _, n in v),
                                         "matches_analytic": None if expected is None else v == expected}
                                     for k, v in variants.items()}})
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("physics", "ice", "dem"):
        p.add_argument("--" + key, type=Path, required=True)
        p.add_argument("--" + key + "-oid", required=True)
    p.add_argument("--json", type=Path, required=True)
    a = p.parse_args()
    try:
        modules = {k: load_verified("audit_" + k, getattr(a, k), getattr(a, k + "_oid"))
                   for k in ("physics", "ice", "dem")}
        reports = evaluate(modules["physics"], modules["ice"], modules["dem"])
        divergent = [r["case"] for r in reports if not r["all_equal"]]
        analytic_failures = [{"case": r["case"], "variant": k} for r in reports for k,v in r["variants"].items() if v["matches_analytic"] is False]
        result = {"schema": "tensor.rainflow-equivalence-audit/v1",
                  "verdict": "DIVERGENCE" if divergent or analytic_failures else "MATCH_ON_PROBED_CASES",
                  "source_git_blobs": {k: getattr(a, k + "_oid") for k in modules},
                  "numpy_version": np.__version__, "cases": reports,
                  "divergent_cases": divergent, "analytic_mismatches": analytic_failures,
                  "scope": "bounded synthetic histories; no standard-wide certification or life prediction"}
        code = int(bool(divergent or analytic_failures))
    except Exception as e:
        result = {"schema": "tensor.rainflow-equivalence-audit/v1", "verdict": "WITHHELD", "error": str(e)}
        code = 2
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["verdict"])
    return code


if __name__ == "__main__":
    sys.exit(main())
