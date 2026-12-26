"""Optional integration tests with a real MPI launcher and the installed MPI runtime."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "tools/verify_mixed_vjp_mpi.py"
KERNEL = ROOT / "src/tensorphysics/mixed_vjp.py"
LAUNCHER = shutil.which("mpiexec")


def launch(out, ranks=2, command=None):
    pytest.importorskip("mpi4py")
    pytest.importorskip("torch")
    if not LAUNCHER or any(k in os.environ for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")):
        pytest.skip("Standalone MPI launcher required")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    command = command or [str(PROBE)]
    return subprocess.run(
        [LAUNCHER, "-n", str(ranks), sys.executable, *command, "--out", str(out)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
    )


def test_reject_single_rank(tmp_path):
    out = tmp_path / "mpi.json"
    proc = launch(out, ranks=1)
    assert proc.returncode != 0
    assert "requires 2 to 19 MPI ranks" in proc.stderr
    assert not out.exists()


def test_mpi_probe(tmp_path):
    out = tmp_path / "mpi.json"
    proc = launch(out)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["environment"]["parallelism"]["ranks"] == 2
    assert result["environment"]["cpu"]
    digest = hashlib.sha256(KERNEL.read_bytes()).hexdigest()
    assert result["implementation"]["revision"] == "sha256:" + digest
    assert result["provenance"]["kernel_sha256_by_rank"] == [digest, digest]
    assert result["provenance"]["script_sha256"] == hashlib.sha256(PROBE.read_bytes()).hexdigest()
    assert result["workload"]["configuration"]["row_offsets"] == [0, 9, 19]
    assert result["validation"]["correctness"] == "passed"
    metrics = {m["name"]: m["value"] for m in result["metrics"]}
    for mode, tol in [("float64", 1e-12), ("float32", 1e-5)]:
        for op in ("allreduce", "iallreduce"):
            name = mode + "_" + op
            assert metrics[name + "_forward_tile_max_abs"] == 0
            assert metrics[name + "_forward_max_abs"] < 1e-12
            assert metrics[name + "_vjp_relative_l2"] < tol
            assert metrics[name + "_elapsed"] > 0
            if mode == "float32":
                assert metrics[name + "_vjp_fp32_ref_max_abs"] == 0


@pytest.mark.parametrize("case", ["different_sources", "fp64_only"])
def test_reject_inconsistent_or_wrong_precision_kernel(tmp_path, case):
    # Negative controls only. Load a fresh copy through the real package and MPI.
    # One rank gets an extra newline, or both ranks run the genuine FP64 path.
    variant = KERNEL.read_bytes() + b"\n"
    if case == "fp64_only":
        variant += b"""
original_mm = mixed_mm
def mixed_mm(a, x, mode="float64"):
    return original_mm(a, x, "float64")
"""
    (tmp_path / "mixed_vjp.py").write_bytes(variant)
    runner = """
import runpy, sys
from mpi4py import MPI
import tensorphysics
case, folder = sys.argv[1:3]
if case == "fp64_only" or MPI.COMM_WORLD.rank == 1:
    tensorphysics.__path__.insert(0, folder)
sys.argv = sys.argv[3:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    out = tmp_path / "mpi.json"
    proc = launch(out, command=["-c", runner, case, str(tmp_path), str(PROBE)])
    assert proc.returncode != 0
    if case == "different_sources":
        assert "identical mixed_vjp and probe sources" in proc.stderr
        assert not out.exists()
    else:
        result = json.loads(out.read_text(encoding="utf-8"))
        assert result["validation"]["correctness"] == "failed"
        metrics = {m["name"]: m["value"] for m in result["metrics"]}
        for op in ("allreduce", "iallreduce"):
            assert metrics[f"float32_{op}_vjp_relative_l2"] < 1e-12
            assert metrics[f"float32_{op}_vjp_fp32_ref_max_abs"] > 0
