"""CPU MPI correctness probe for TensorPhysics #751 (optional torch, numpy, mpi4py).

OMP_NUM_THREADS=1 PYTHONPATH=src mpiexec -n 2 python tools/verify_mixed_vjp_mpi.py --out mpi.json

Rows of A are partitioned, X is replicated. Each rank owns a slice of Y = AX
and its cotangent G. The full dX is the sum of local A.T @ G contributions.
The fixed test case is replicated for independent unsharded FP64 validation.
"""
import argparse
import hashlib
import json
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mpi4py
import torch
from mpi4py import MPI

from tensorphysics import mixed_vjp

ROWS, INNER, RHS = 19, 9, 64
SEED = 751
TOLERANCES = {"float64": 1e-12, "float32": 2e-5}


def source_digest(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (TypeError, OSError):
        # A local file error must not strand the other ranks in allgather.
        return None


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name" and value.strip():
                return value.strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def fp32_reference(comm, a, g):
    """Independent eager FP32 products and FP64 sums, in the probe's tile order."""
    parts = []
    for gg in g.chunk(2, dim=1):
        local = (a.T.float() @ gg.float()).double().contiguous()
        total = torch.empty_like(local)
        comm.Allreduce(local.numpy(), total.numpy(), op=MPI.SUM)
        parts.append(total)
    return torch.cat(parts, dim=1)


def distributed_vjp(comm, a, x, g, mode, nonblocking):
    """Keep each send/receive buffer alive until the corresponding request completes."""
    outputs, gradients, requests = [], [], []
    for xx, gg in zip(x.chunk(2, dim=1), g.chunk(2, dim=1)):
        xx = xx.contiguous().requires_grad_()
        y = mixed_vjp.mixed_mm(a, xx, mode)
        (dx,) = torch.autograd.grad(y, xx, gg)
        outputs.append(y.detach())
        total = torch.empty_like(dx, memory_format=torch.contiguous_format)
        gradients.append(total)
        send = dx.contiguous().numpy()
        if nonblocking:
            # Issue chunk 0 before computing chunk 1, without assuming async progress.
            req = comm.Iallreduce(send, total.numpy(), op=MPI.SUM)
            requests.append((req, send))
        else:
            comm.Allreduce(send, total.numpy(), op=MPI.SUM)
    for req, _ in requests:
        req.Wait()
    return torch.cat(outputs, dim=1), torch.cat(gradients, dim=1)


def run(comm):
    gen = torch.Generator().manual_seed(SEED)
    a, x, g = [
        torch.randn(*shape, generator=gen, dtype=torch.float64)
        for shape in [(ROWS, INNER), (INNER, RHS), (ROWS, RHS)]
    ]
    cuts = [ROWS * i // comm.size for i in range(comm.size + 1)]
    rows = slice(cuts[comm.rank], cuts[comm.rank + 1])
    ref_y, ref_dx = (a @ x)[rows], a.T @ g
    fp32_dx = fp32_reference(comm, a[rows], g[rows])
    # An unsharded GEMM may use a different accumulation order. Require bitwise
    # identity against eager FP64 on the same tile and tolerance against full GEMM.
    tile_y = torch.cat([a[rows] @ xx.contiguous() for xx in x.chunk(2, dim=1)], dim=1)
    metrics = []
    # The case must be sensitive to silently substituting an FP64 backward pass.
    passed = bool(torch.isfinite(fp32_dx).all()) and not torch.allclose(
        fp32_dx, ref_dx, rtol=1e-12, atol=1e-12
    )

    def record(name, value, unit="1"):
        metrics.append({
            "name": name, "value": comm.allreduce(float(value), op=MPI.MAX),
            "unit": unit, "kind": "derived" if unit == "1" else "measured",
            "aggregation": "max over ranks", "better": "lower",
        })

    for mode, tol in TOLERANCES.items():
        for nonblocking in (False, True):
            key = mode + ("_iallreduce" if nonblocking else "_allreduce")
            args = (comm, a[rows], x, g[rows], mode, nonblocking)
            distributed_vjp(*args)  # warm up autograd and collective setup
            comm.Barrier()
            started = MPI.Wtime()
            y, dx = distributed_vjp(*args)
            record(key + "_elapsed", MPI.Wtime() - started, "s")
            finite = bool(
                torch.isfinite(y).all() and torch.isfinite(dx).all()
                and torch.isfinite(fp32_dx).all()
            )
            if not comm.allreduce(finite, op=MPI.LAND):
                passed = False
                continue
            record(key + "_forward_max_abs", (y - ref_y).abs().max())
            record(key + "_vjp_relative_l2", (dx - ref_dx).norm() / ref_dx.norm())
            record(key + "_forward_tile_max_abs", (y - tile_y).abs().max())
            if mode == "float32":
                record(key + "_vjp_fp32_ref_max_abs", (dx - fp32_dx).abs().max())
                passed &= torch.equal(dx, fp32_dx)
            passed &= (
                y.dtype == dx.dtype == torch.float64
                and torch.equal(y, tile_y)
                and torch.allclose(y, ref_y, rtol=1e-12, atol=1e-12)
                and torch.allclose(dx, ref_dx, rtol=tol, atol=tol)
            )

    if comm.allreduce(sys.platform in ("linux", "darwin"), op=MPI.LAND):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record("peak_process_rss", rss * (1024 if sys.platform == "linux" else 1), "B")
    return comm.allreduce(passed, op=MPI.LAND), cuts, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    if not 2 <= comm.size <= ROWS:
        parser.error(f"requires 2 to {ROWS} MPI ranks")
    sources = comm.allgather((source_digest(mixed_vjp.__file__), source_digest(__file__)))
    digest, script_digest = sources[0]
    if not digest or not script_digest or any(pair != sources[0] for pair in sources):
        parser.error("all MPI ranks require readable, identical mixed_vjp and probe sources")
    started = datetime.now(timezone.utc)
    passed, cuts, metrics = run(comm)
    if comm.rank == 0:
        result = {
            "schema_version": "1.1.0",
            "run_id": str(uuid.uuid4()),
            "benchmark": {"benchmark_id": "mixed-vjp-mpi-cpu", "version": "1.1.0"},
            "implementation": {"project": "TensorPhysics", "revision": "sha256:" + digest},
            "provenance": {
                "script_sha256": script_digest,
                "kernel_sha256_by_rank": [kernel for kernel, _ in sources],
            },
            "workload": {
                "workload_id": "row-sharded-gemm-vjp", "version": "1.0.0",
                "configuration": {
                    "mnk": [ROWS, RHS, INNER], "seed": SEED, "row_offsets": cuts,
                    "rhs_chunks": 2, "vjp_rtol_atol": TOLERANCES,
                    "global_forward_rtol_atol": 1e-12, "tile_forward_rtol_atol": 0,
                    "fp32_reference_rtol_atol": 0,
                },
                "repetitions": 1,
            },
            "environment": {
                "architecture": platform.machine(), "os": platform.system(), "cpu": cpu_model(),
                "runtime": {"python": platform.python_version(), "mpi": MPI.Get_library_version().rstrip("\x00").strip()},
                "dependencies": {"torch": torch.__version__, "mpi4py": mpi4py.__version__},
                "parallelism": {"ranks": comm.size, "torch_threads": torch.get_num_threads()},
            },
            "execution": {
                "status": "success" if passed else "failed", "started_at": started.isoformat(),
                "ended_at": datetime.now(timezone.utc).isoformat(), "exit_code": int(not passed),
                "notes": "One warmup then one timed call per path. RSS includes Python and Torch.",
            },
            "metrics": metrics,
            "validation": {
                "schema": "not_checked", "execution": "passed" if passed else "failed",
                "correctness": "passed" if passed else "failed",
                "reproducibility": "not_checked", "comparability": "not_checked",
                "details": "CPU operator check only. No GPU, scaling or overlap speedup claim.",
            },
        }
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
