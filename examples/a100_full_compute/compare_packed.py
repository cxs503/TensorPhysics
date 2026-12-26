"""Paired FP64 PCG solves. The reference and candidate share a TensorFEM mesh."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import median

import torch

from run import Elasticity, PIN, cases, synchronize


def compare(fem, device, n, batch, repeats, seed=83021):
    if batch < 2 or repeats < 5:
        raise ValueError("need a batch of at least two and at least five pairs")
    hardware = "CPU"
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("require one visible CUDA device")
        info = torch.cuda.get_device_properties(device)
        hardware = info.name
        if (
            "A100" not in hardware
            or "SXM" not in hardware
            or "MIG" in hardware
            or info.total_memory < 75 * 1024**3
        ):
            raise RuntimeError("require full A100 SXM 80GB")
    elif device.type != "cpu":
        raise ValueError("choose cpu or cuda")
    mesh = Elasticity(fem, n, device)
    synchronize(device)
    start = time.perf_counter()
    mesh.prepare_packed()
    synchronize(device)
    setup = time.perf_counter() - start
    k = mesh.packed_csr
    cached = sum(
        t.numel() * t.element_size()
        for t in (k.crow_indices(), k.col_indices(), k.values(), mesh.packed_upper)
    )
    # Different physical problems in successive pairs. Reuse the exact
    # same parameters for the two solvers within a pair.
    warm = cases(batch, seed - 1, device)
    rows = []
    for layout in (False, True):
        mesh.solve_batch(warm, packed=layout)
    for i in range(repeats):
        params = cases(batch, seed + i, device)
        values, row = {}, dict(seed=seed + i, first="packed" if i % 2 else "split")
        for packed in (True, False) if i % 2 else (False, True):
            key = "packed" if packed else "split"
            synchronize(device)
            start = time.perf_counter()
            x, iterations, residuals = mesh.solve_batch(params, packed=packed)
            synchronize(device)
            row[key + "_s"] = time.perf_counter() - start
            row[key + "_iterations"] = iterations
            row[key + "_residual_max"] = max(residuals)
            values[packed] = x
        denom = values[False].norm(dim=1)
        err = float(((values[False] - values[True]).norm(dim=1) / denom).max())
        if not math.isfinite(err) or err > 1e-7:
            raise ArithmeticError("packed and split physical fields differ")
        row["max_displacement_rel_l2"] = err
        rows.append(row)
    return dict(
        schema="tensorphysics.a100.packed-pcg/1",
        fem_pin=PIN,
        run_py_sha256=hashlib.sha256(
            Path(__file__).with_name("run.py").read_bytes()
        ).hexdigest(),
        device=str(device),
        hardware=hardware,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        cells_per_axis=n,
        dofs=mesh.nd,
        batch=batch,
        pairs=rows,
        packed_setup_s=setup,
        extra_packed_tensor_bytes=cached,
        packed_rows=k.shape[0],
        median_split_over_packed=median(r["split_s"] / r["packed_s"] for r in rows),
        total_ratio_including_packing=sum(r["split_s"] for r in rows)
        / (setup + sum(r["packed_s"] for r in rows)),
        faster_pairs=sum(r["packed_s"] < r["split_s"] for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fem", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--sizes", nargs="+", type=int, default=[6, 12])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with args.out.open("x") as stream:
        for n in args.sizes:
            row = compare(
                args.fem, torch.device(args.device), n, args.batch, args.repeats
            )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(n, row["median_split_over_packed"], row["faster_pairs"], flush=True)
