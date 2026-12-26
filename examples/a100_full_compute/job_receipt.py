"""Check a completed A100 FEM job before publishing its local receipt."""

import csv
import json
import sys
from pathlib import Path

from dashboard import render


def check(root, profile, seconds):
    def require(name):
        path = root / name
        if not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise ValueError(f"missing or empty artifact {name}")
        return path

    uid = require("gate/uuid.txt").read_text().strip()
    if not uid.startswith("GPU-"):
        raise ValueError("missing CUDA UUID")
    with require("telemetry.csv").open() as stream:
        if not any(
            len(row) == 7 and row[1].strip() == uid for row in csv.reader(stream)
        ):
            raise ValueError("missing telemetry for selected board")
    for name in ("env/env-report.json", "gpu.txt", "env.txt", "card-samples.csv"):
        require(name)
    fem = require("fem-revision.txt").read_text().strip()
    tuning = json.loads(require("mode-05.json").read_text())["tuning"]
    fastest = min(tuning["layout_medians"], key=lambda x: x["seconds"])
    batch, layout = tuning["selected_fem_batch"], tuning["selected_fem_layout"]
    if (fastest["fem_batch"], fastest["fem_layout"]) != (batch, layout):
        raise ValueError("inconsistent calibration winner")

    def check_layout(row):
        if (row["fem_batch"], row["fem_layout"]) != (batch, layout):
            raise ValueError("evaluation did not use the calibrated layout")

    modes = ["01", "02", "05", "06"] + (["07"] if seconds else [])
    for mode in modes:
        data = json.loads(require(f"mode-{mode}.json").read_text())
        rows = data["records"]
        if not any(r["mode"] == mode for r in rows) or not all(
            r["device_uuid"] == uid and r["fem_pin"] == fem for r in rows
        ):
            raise ValueError(f"missing mode {mode} measurements")
        if mode != "05":
            for row in rows:
                check_layout(row)
        if mode == "07" and (
            not data["soak"]["complete"] or data["soak"]["timed_s"] < seconds
        ):
            raise ValueError("incomplete soak")
    for i in range(1, 6):
        for mode in ("03", "04"):
            path = require(f"pair-{i}-{mode}.json")
            (row,) = json.loads(path.read_text())["records"]
            check_layout(row)
            if row["device_uuid"] != uid or row["fem_pin"] != fem:
                raise ValueError(f"wrong board or solver revision in {path}")
    if render(root) != 5:
        raise ValueError("expected five validated GPU pairs")
    if profile:
        for name in (
            "overlap.nsys-rep",
            "overlap.sqlite",
            "ncu-01.ncu-rep",
            "ncu-02.ncu-rep",
        ):
            require(name)
        trace = json.loads(require("trace-overlap.json").read_text())
        if trace.get("status") != "measured":
            raise ValueError("kernel overlap unverified")
    return {
        "schema": "tensorphysics.a100.fem-job/1",
        "demo": require("demo-revision.txt").read_text().strip(),
        "fem": fem,
        "validated_pairs": 5,
        "fem_layout": layout,
        "fem_batch": batch,
        "profile": profile,
        "mode_07": "completed" if seconds else "skipped",
        "requested_soak_s": seconds,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = check(root, sys.argv[2] == "1", int(sys.argv[3]))
    with (root / "receipt.json").open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
