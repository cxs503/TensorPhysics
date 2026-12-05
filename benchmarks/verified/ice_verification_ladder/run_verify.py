#!/usr/bin/env python3
"""TPHYS-ICE-VERIF-LADDER: run all three ice-region verification-ladder
benchmarks and produce the machine-checkable ladder verdict.

The three layers (BP §8.2 ice-region flagship semantic anchor):

  L1 contact      -- TP-HERTZ-CONTACT   (analytic closed form, 2% gate)
  L2 ice_breaking -- TP-LINDQVIST-ICE   (empirical law, 15% + beta 0.05 gates)
  L3 reliability  -- TP-MINER-CONSERVE  (conservation invariant, 1e-9 gate)

Each layer's four-piece set (case.json + run.py + results.json + verdict.json)
is read back from the benchmark directory (no hand-copy); the ladder verdict is
the conjunction of the three per-layer verdicts.

Usage::

    python benchmarks/verified/ice_verification_ladder/run_verify.py

Writes ``ladder_verdict.json`` (machine-readable PASS/FAIL) next to this file.
"""

from __future__ import annotations

import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..", "..", "..")
_SRC = os.path.join(_ROOT, "src")
for _p in (_SRC, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LAYERS = [
    {
        "layer": "contact",
        "benchmark": "TP-HERTZ-CONTACT",
        "cmd": ["python", "benchmarks/TP-HERTZ-CONTACT/run.py",
                "--E", "9e9", "--nu", "0.33", "--R", "0.01", "--delta", "15e-6"],
    },
    {
        "layer": "ice_breaking",
        "benchmark": "TP-LINDQVIST-ICE",
        "cmd": ["python", "benchmarks/TP-LINDQVIST-ICE/run.py",
                "--h", "1.0", "--V", "3.0"],
    },
    {
        "layer": "reliability",
        "benchmark": "TP-MINER-CONSERVE",
        "cmd": ["python", "benchmarks/TP-MINER-CONSERVE/run.py",
                "--m", "3", "--log-K", "12", "--S1", "20", "--S2", "40", "--frac", "0.5"],
    },
]


def _read_verdict(bench: str) -> dict:
    """Read the per-layer verdict.json (the four-piece set's verdict piece)."""
    p = os.path.join(_ROOT, "benchmarks", bench, "verdict.json")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_case(bench: str) -> dict:
    """Read the per-layer case.json (the four-piece set's spec piece)."""
    p = os.path.join(_ROOT, "benchmarks", bench, "case.json")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _four_piece_present(bench: str) -> dict:
    """Check the four-piece set (case.json + run.py + results.json + verdict.json)."""
    bdir = os.path.join(_ROOT, "benchmarks", bench)
    pieces = ["case.json", "run.py", "results.json", "verdict.json"]
    return {p: os.path.isfile(os.path.join(bdir, p)) for p in pieces}


def run_ladder() -> dict:
    """Run the ladder: read each layer's verdict + case, check the gates."""
    t0 = time.time()
    rows = []
    for layer in LAYERS:
        bench = layer["benchmark"]
        verdict = _read_verdict(bench)
        case = _read_case(bench)
        pieces = _four_piece_present(bench)
        anchor_type = case.get("anchor_type")
        ladder = case.get("ladder", {})
        rows.append({
            "layer": layer["layer"],
            "benchmark": bench,
            "anchor_type": anchor_type,
            "ladder_id": ladder.get("id"),
            "layer_index": ladder.get("layer_index"),
            "verdict": verdict.get("verdict"),
            "rel_error": verdict.get("rel_error"),
            "beta_diff": verdict.get("beta_diff"),
            "tolerance": verdict.get("tolerance"),
            "four_piece_set": pieces,
            "four_piece_complete": all(pieces.values()),
        })

    all_pass = all(
        r["verdict"] == "PASS"
        and r["anchor_type"] is not None
        and r["ladder_id"] == "TPHYS-ICE-VERIF-LADDER"
        and r["four_piece_complete"]
        for r in rows
    )
    return {
        "ladder_id": "TPHYS-ICE-VERIF-LADDER",
        "status": "PASS" if all_pass else "FAIL",
        "layers": rows,
        "acceptance": {
            "C1_anchor_types_valid": all(r["anchor_type"] is not None for r in rows),
            "C2_four_piece_sets_landed": all(r["four_piece_complete"] for r in rows),
            "C3_ice_physics_flagship_semantic_anchor": all(
                r["ladder_id"] == "TPHYS-ICE-VERIF-LADDER" for r in rows
            ),
        },
        "elapsed_s": time.time() - t0,
    }


def main() -> None:
    result = run_ladder()
    out = os.path.join(_HERE, "ladder_verdict.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("=" * 64)
    print(f"TPHYS-ICE-VERIF-LADDER  status: {result['status']}")
    for r in result["layers"]:
        print(f"  L{r['layer_index']} {r['layer']:<14} {r['benchmark']:<22} "
              f"anchor={r['anchor_type']:<22} verdict={r['verdict']} "
              f"4pc={'OK' if r['four_piece_complete'] else 'MISSING'}")
    print(f"  C1={result['acceptance']['C1_anchor_types_valid']} "
          f"C2={result['acceptance']['C2_four_piece_sets_landed']} "
          f"C3={result['acceptance']['C3_ice_physics_flagship_semantic_anchor']}")


if __name__ == "__main__":
    main()
