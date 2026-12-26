"""Offline TensorData fingerprint and verification for an A100 field archive.

Check out cxs503/TensorData at the PIN below. From this directory run

python register_fields.py --data /path/to/TensorData --report /path/to/pair-1-03.json --out fields.json

Repeat with --verify to validate the receipt against the original artifacts.
This local quarantined sidecar has no model loader, catalog ID or approval.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np

PIN = "3572e8dd8e846d569db16c64043ccf0f97466ba9"
SOURCE = "tensordata/modelreg/schema.py"
SHA256 = "431e6023902f319529031699efc9f1ca36ffac2596790c7506ced8333f7f6aee"


def load_schema(root):
    """Use only the exact upstream bytes checked here, including at execution."""
    source = (root / SOURCE).read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError(f"TensorData source mismatch, use {PIN}")
    module = ModuleType("a100_tensordata_schema")
    exec(compile(source, SOURCE, "exec"), module.__dict__)
    return module


def receipt(root, report, index=0):
    schema = load_schema(root)
    result = json.loads(report.read_text())
    if result["schema"] not in ("tensor-a100-demo/1", "tensor-a100-demo/2"):
        raise ValueError("unexpected experiment schema")
    record = result["records"][index]
    name = record["raw_fields"]
    if not name or Path(name).name != name or not name.endswith(".npz"):
        raise ValueError("need a local --save-fields NPZ")
    path = report.parent / name
    if path.is_symlink():
        raise ValueError("field archive must be local")
    if not 0 <= record["max_relative_residual"] <= 1e-8:
        raise ValueError("failed residual gate")
    n, rows = record["mesh"], record["cases"]
    dofs = 3 * (n + 1) ** 3
    if n < 2 or n % 2 or dofs != record["dofs"] or rows <= 0:
        raise ValueError("invalid mesh or case count")
    with np.load(path, allow_pickle=False) as data:
        train = {k: data[k] for k in ("parameters", "displacement")}
        test = {k: data[k] for k in ("holdout_parameters", "holdout_truth")}
    p, u = train.values()
    hp, hu = test.values()
    for x, y, count in ((p, u, rows), (hp, hu, len(hp))):
        if not count or x.shape != (count, 5) or y.shape != (count, dofs):
            raise ValueError("unexpected field dimensions")
        if any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (x, y)):
            raise ValueError("nonfinite or non-FP64 field")
        if np.any(x[:, :2] <= 0) or y.reshape(count, -1, n + 1, 3)[:, :, 0].any():
            raise ValueError("invalid modulus or nonzero clamped displacement")
    if len(np.unique(np.concatenate((p, hp)), axis=0)) != len(p) + len(hp):
        raise ValueError("duplicate case or holdout leakage")
    digest = hashlib.sha256(p.tobytes())
    digest.update(u.tobytes())
    if digest.hexdigest() != record["data_sha256"]:
        raise ValueError("training array digest mismatch")
    problem = dict(
        mesh=n,
        dofs=dofs,
        fem_pin=record["fem_pin"],
        physics="unit cube, HEX8, y=0.5 layers, nu=0.3, clamped x=0, traction x=1",
        columns=["E_lower", "E_upper", "tx", "ty", "tz"],
        units="nondimensional",
        output="nodal xyz displacement, x fastest",
    )
    train_fp = schema.fingerprint_arrays(
        train, dict(problem, split="train", seed=record["seed"])
    )
    holdout = schema.fingerprint_arrays(
        test,
        dict(
            problem,
            split="holdout",
            seed=record.get("holdout_seed", record["seed"] + 999999),
        ),
    )
    binding = dict(
        fingerprint=train_fp["fingerprint"],
        fingerprint_recipe=dict(
            train_fp, table_path=name, array_digests=train_fp["arrays"]
        ),
    )
    check = schema.check_training_binding({"training_data": binding}, report.parent)
    if check["status"] != "ok":
        raise ValueError("TensorData training binding failed")
    return schema.finalize(
        dict(
            schema="tensorphysics.a100.field-binding/1",
            tensordata_pin=PIN,
            source=dict(
                report=report.name,
                record_index=index,
                report_sha256=schema.sha256_file(report),
                archive=name,
                archive_sha256=schema.sha256_file(path),
            ),
            producer=dict(
                tool="TensorPhysics/examples/a100_full_compute/run.py",
                work_package="A100 Full-Compute Demo",
                actor_type="unknown",
                method="numerical simulation",
                torch=record["torch"],
                mode=record["mode"],
            ),
            rights=dict(
                status="unknown",
                license="NOASSERTION",
                lifecycle="quarantine",
                permitted_purposes=[],
            ),
            training_data=binding,
            holdout=holdout,
            training_binding=check["status"],
            reported_max_relative_residual=record["max_relative_residual"],
        )
    )


def register(root, report, output, index=0, verify=False):
    current = receipt(root, report, index)
    if verify:
        if json.loads(output.read_text()) != current:
            raise ValueError("field receipt does not match current data and run")
    else:
        with output.open("x") as out:
            json.dump(current, out, indent=2, allow_nan=False)
            out.write("\n")
    return current["manifest_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "report", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(register(args.data, args.report, args.out, args.index, args.verify))
