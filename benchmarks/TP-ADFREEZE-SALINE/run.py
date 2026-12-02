#!/usr/bin/env python
"""Benchmark TP-ADFREEZE-SALINE: salinity penalty on adfreeze strength.

One-click reproduction of the case spec in ``case.json``:

    ratio = tau_adfreeze(T, S=32 g/kg) / tau_adfreeze(T, S=0)   at T = -10 degC

Both states share the same contact time, roughness and joint gap, so the
ratio isolates the saline-ice penalty (brine volume fraction + liquidus
undercooling shift) of the TensorPhysics adfreeze model
(:mod:`tensorphysics.ice.adfreeze`).

The reference datum is the order-of-magnitude value from the Jordaan (2001)
review, transcribed in-repo as ``SALINE_TO_FRESH_RATIO`` in
``src/tensorphysics/ice/references.py`` (ratio 0.50, band +-0.10).

Usage
-----
    python benchmarks/TP-ADFREEZE-SALINE/run.py --temp -10 --salinity 32 --contact-time 1e5

Writes ``results.json`` next to this script and prints a PASS/FAIL line.
Exit code 0 = PASS, 1 = FAIL.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorphysics.ice.adfreeze import (  # noqa: E402
    adfreeze_strength_state,
    brine_volume_fraction,
    seawater_freezing_point,
)


def evaluate(temp_c: float, salinity_gkg: float, contact_time_s: float,
             roughness_um: float) -> dict:
    """Compute the saline/freshwater adfreeze strength ratio and its factors."""
    saline = adfreeze_strength_state(
        ice_temperature_c=temp_c,
        contact_time_s=contact_time_s,
        salinity_gkg=salinity_gkg,
        roughness_um=roughness_um,
    )
    fresh = adfreeze_strength_state(
        ice_temperature_c=temp_c,
        contact_time_s=contact_time_s,
        salinity_gkg=0.0,
        roughness_um=roughness_um,
    )
    ratio = saline.tau_adfreeze_mpa / fresh.tau_adfreeze_mpa
    return {
        "inputs": {
            "T_C": temp_c,
            "salinity_gkg": salinity_gkg,
            "contact_time_s": contact_time_s,
            "roughness_um": roughness_um,
        },
        "saline": saline.as_dict(),
        "freshwater": fresh.as_dict(),
        "brine_volume_fraction": brine_volume_fraction(temp_c, salinity_gkg),
        "seawater_freezing_point_C": seawater_freezing_point(salinity_gkg),
        "ratio": ratio,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temp", type=float, default=None, help="ice temperature [degC]")
    ap.add_argument("--salinity", type=float, default=None, help="bulk salinity [g/kg]")
    ap.add_argument("--contact-time", type=float, default=None, help="contact time [s]")
    ap.add_argument("--roughness", type=float, default=None, help="steel Ra [um]")
    ap.add_argument("--case", type=pathlib.Path, default=_HERE / "case.json")
    ap.add_argument("--out", type=pathlib.Path, default=_HERE / "results.json")
    args = ap.parse_args(argv)

    case = json.loads(args.case.read_text())
    p = dict(case["params"])
    if args.temp is not None:
        p["T_C"] = args.temp
    if args.salinity is not None:
        p["salinity_gkg"] = args.salinity
    if args.contact_time is not None:
        p["contact_time_s"] = args.contact_time
    if args.roughness is not None:
        p["roughness_um"] = args.roughness

    res = evaluate(p["T_C"], p["salinity_gkg"], p["contact_time_s"], p["roughness_um"])

    ref = case["ref"][0]
    tol = case["tolerance"]["rel_tol"]
    rel_error = abs(res["ratio"] - ref["value"]) / abs(ref["value"])
    verdict = "PASS" if rel_error <= tol else "FAIL"

    out = {
        "code": case["code"],
        "verdict": verdict,
        "ref": ref,
        "got": {"saline_to_fresh_strength_ratio": res["ratio"]},
        "rel_error": {"saline_to_fresh_strength_ratio": rel_error},
        "tolerance": case["tolerance"],
        "detail": res,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"{verdict} ratio={res['ratio']:.4f} ref={ref['value']:.4f} "
        f"rel_error={rel_error:.4f} (tol {tol:.2f}) -> {args.out}"
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
