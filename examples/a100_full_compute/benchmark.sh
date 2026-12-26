#!/usr/bin/env bash
# TensorBench launches this from examples/a100_full_compute. The runner keeps
# stdout as a checksummed artifact, so preserve the full campaign record there.
set -euo pipefail
python - <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

workload = json.loads(Path("benchmark.json").read_text())["workload"]
options = workload["configuration"]
fem = os.environ.get("TENSORFEM_SOURCE", "../../../TensorFEM-a100")
command = [sys.executable, "run.py", "--fem", fem]
for name, value in options.items():
    command.extend(["--" + name.replace("_", "-"), str(value)])
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "campaign.json"
    subprocess.run(command + ["--out", str(path)], stdout=subprocess.DEVNULL, check=True)
    record = json.loads(path.read_text())
    print(json.dumps(record, allow_nan=False))
    row, = record["records"]
    if (row["hardware"] != "CPU" or row["mode"] != "04"
            or row["timed_solves"] != options["cases"]
            or row["train_steps"] != options["steps"] * (options["cases"] // options["group"])
            or len(row["holdout_corrected_error"]) != options["holdout"]
            or len(row["holdout_relative_l2"]) != options["holdout"]):
        raise ValueError("unexpected workload or incomplete holdout")
    metrics = {
        "max_relative_residual": row["max_relative_residual"],
        "max_corrected_error": max(row["holdout_corrected_error"]),
        "max_prediction_error": max(row["holdout_relative_l2"]),
    }
    Path(workload["output"]["metrics_file"]).write_text(json.dumps(metrics, allow_nan=False))
PY
