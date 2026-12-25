"""Check four TensorBench records before an isolated, unverified SQLite registration."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator, FormatChecker

from verify_shared_vjp import check_sources, sha256


def validate(folder, root):
    check_sources(root, "TensorBench")
    schema = json.loads((root / "TensorBench/schemas/benchmark-result.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    tools = Path(__file__).resolve().parent
    digest = sha256(tools.parent / "src/tensorphysics/mixed_vjp.py")
    reports = {}
    for case, count in (("lbm-packed", 2), ("lbm-split", 3), ("dg-rk4", 80), ("mpi", None)):
        raw = (folder / f"{case}.json").read_bytes()
        run = json.loads(raw)
        validator.validate(run)
        metrics = {m["name"]: m["value"] for m in run["metrics"]}
        if (len(metrics) != len(run["metrics"]) or not all(map(math.isfinite, metrics.values()))
                or run["implementation"]["project"] != "TensorPhysics"
                or run["implementation"]["revision"] != "sha256:" + digest
                or run["execution"]["status"] != "success"
                or run["validation"]["execution"] != "passed"
                or run["validation"]["correctness"] != "passed"):
            raise ValueError(f"invalid run or wrong kernel for {case}")
        config = run["workload"]["configuration"]
        if count is not None:
            solver = "TensorDG" if case == "dg-rk4" else "TensorLBM"
            if (run["benchmark"]["benchmark_id"] != "shared-vjp-cpu"
                    or run["workload"]["workload_id"] != case
                    or config[solver] != check_sources(root, solver)
                    or config["runner_sha256"] != sha256(tools / "verify_shared_vjp.py")
                    or metrics["native_mixed_mm_calls"] or metrics["native_mixed_vjp_calls"]
                    or metrics["shared_mixed_mm_calls"] != count
                    or metrics["shared_mixed_vjp_calls"] != count
                    or metrics["checkpoint_vjp_max_abs"] != 0):
                raise ValueError(f"unexpected solver path for {case}")
            for index in range(2 if case == "dg-rk4" else 1):
                for suffix in ("vjp_relative_l2", "directional_fd_relative"):
                    if not 0 <= metrics[f"input_{index}_{suffix}"] <= 1e-5:
                        raise ValueError(f"failed {case} gradient check")
        else:
            ranks = run["environment"]["parallelism"]["ranks"]
            if (run["benchmark"]["benchmark_id"] != "mixed-vjp-mpi-cpu" or ranks < 2
                    or run["provenance"]["kernel_sha256_by_rank"] != [digest] * ranks
                    or run["provenance"]["script_sha256"] != sha256(tools / "verify_mixed_vjp_mpi.py")):
                raise ValueError("invalid MPI evidence")
            for op in ("allreduce", "iallreduce"):
                if metrics[f"float32_{op}_vjp_fp32_ref_max_abs"] != 0:
                    raise ValueError("MPI gradient differs from tiled FP32 reference")
        reports[case] = dict(run_id=run["run_id"], sha256=hashlib.sha256(raw).hexdigest())
    if len({r["run_id"] for r in reports.values()}) != len(reports):
        raise ValueError("duplicate run IDs")
    return {"module_path": "src/tensorphysics/mixed_vjp.py", "entry": "mixed_mm",
            "revision": "sha256:" + digest, "reports": reports, "verified": False}


def offline_check(root, metadata):
    check_sources(root, "TensorPlatform")
    sys.path.insert(0, str(root / "TensorPlatform/backend"))
    from services.capability_registry import CapabilityRegistry

    cid = "tensorphysics.mixed_mm"
    with TemporaryDirectory() as tempdir:
        registry = CapabilityRegistry(Path(tempdir) / "capability.db")
        try:
            created = registry.register(cid, metadata=metadata)
            updated = registry.register(cid, metadata=metadata)
            record = registry.get(cid)
            if (created["status"] != "created" or updated["status"] != "updated"
                    or registry.count() != 1 or record["claimed_level"] != "WITHHELD"
                    or json.loads(record["metadata"]) != metadata):
                raise RuntimeError("unexpected local SQLite round-trip")
            return {"local_sqlite_only": True, "capability_id": cid,
                    "claimed_level": record["claimed_level"], "count": registry.count(),
                    "operations": ["created", "updated", "read"], "metadata": metadata,
                    "tensorbench_schema": "passed"}
        finally:
            registry.tracer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    base = args.root.resolve()
    print(json.dumps(offline_check(base, validate(args.evidence, base)), indent=2))
