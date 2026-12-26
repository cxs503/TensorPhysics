"""CPU NUMA orchestrator: process-level parallelism across NUMA domains.

Replicates the A100 two-stream pipeline (FEM solve + training concurrent)
at the process level. FEM workers (domains 0-9) solve the current group
while the training worker (domain 10) trains on the previous group.
The evaluation worker (domain 13) does the holdout evaluation at the end.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import torch


def create_shm(name, shape, dtype):
    shm = SharedMemory(create=True, size=int(np.prod(shape)) * np.dtype(dtype).itemsize)
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return shm, arr


def spawn_worker(cmd, log_dir, tag):
    log = open(log_dir / f"{tag}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    return proc, log


def run_cpu_pipeline(args, out_dir):
    demo_dir = Path(__file__).parent.parent
    sys.path.insert(0, str(demo_dir))
    import run as demo

    device = torch.device("cpu")
    # nd = 3 * n_nodes = 3 * (n+1)^3 for a structured hex mesh
    nd = 3 * (args.n + 1) ** 3

    # Create shared memory
    params_shm, params_arr = create_shm("cpu_params", (args.cases, 5), np.float64)
    fields_shm, fields_arr = create_shm("cpu_fields", (args.cases, nd), np.float64)

    # Initialize the model and weights
    model = demo.Operator(args.width)
    keys = list(model.state_dict().keys())
    shapes = [model.state_dict()[k].shape for k in keys]
    offsets = []
    total = 0
    for s in shapes:
        offsets.append(total)
        total += int(np.prod(s))

    wa_shm, wa_arr = create_shm("cpu_wa", (total,), np.float32)
    wb_shm, wb_arr = create_shm("cpu_wb", (total,), np.float32)
    ver_shm, ver_arr = create_shm("cpu_ver", (1,), np.int64)
    ver_arr[0] = 0

    # Write initial weights to buffer A
    with torch.no_grad():
        sd = model.state_dict()
        for j, k in enumerate(keys):
            off = offsets[j]
            size = int(np.prod(shapes[j]))
            wa_arr[off : off + size] = sd[k].numpy().reshape(size)

    # Generate case parameters
    params = demo.cases(args.cases, args.seed, device)
    params_arr[:] = params.numpy()

    # Setup flags directory
    flags_dir = out_dir / "flags"
    flags_dir.mkdir(parents=True, exist_ok=True)
    for f in flags_dir.iterdir():
        f.unlink()

    # Spawn workers
    n_fem = args.n_fem_workers
    procs = []
    logs = []
    base_cmd = [
        sys.executable, "-u",
        str(Path(__file__).parent / "worker.py"),
        "--demo-dir", str(demo_dir),
        "--fem", str(args.fem),
        "--n", str(args.n),
        "--cases", str(args.cases),
        "--group", str(args.group),
        "--width", str(args.width),
        "--steps", str(args.steps),
        "--seed", str(args.seed),
        "--holdout", str(args.holdout),
        "--fem-batch", str(args.fem_batch),
        "--check-every", str(args.check_every),
        "--params-shm", params_shm.name,
        "--fields-shm", fields_shm.name,
        "--weights-a-shm", wa_shm.name,
        "--weights-b-shm", wb_shm.name,
        "--version-shm", ver_shm.name,
        "--weight-total", str(total),
        "--flags-dir", str(flags_dir),
    ]
    if args.warm:
        base_cmd.append("--warm")
    if args.amp:
        base_cmd.append("--amp")

    # FEM workers (domains 0..n_fem-1)
    for j in range(n_fem):
        cmd = [
            "numactl", f"--cpunodebind={j}", f"--membind={j}",
            "env", f"OMP_NUM_THREADS={args.threads}",
        ] + base_cmd + ["--role", "fem", "--worker-id", str(j),
                         "--n-fem-workers", str(n_fem)]
        proc, log = spawn_worker(cmd, out_dir / "worker_logs", f"fem_{j}")
        procs.append(proc)
        logs.append(log)

    # Training worker (domain n_fem)
    cmd = [
        "numactl", f"--cpunodebind={n_fem}", f"--membind={n_fem}",
        "env", f"OMP_NUM_THREADS={args.threads}",
    ] + base_cmd + ["--role", "train", "--worker-id", str(n_fem)]
    proc, log = spawn_worker(cmd, out_dir / "worker_logs", "train")
    procs.append(proc)
    logs.append(log)

    # Evaluation worker (domain n_fem + 1)
    cmd = [
        "numactl", f"--cpunodebind={n_fem + 1}", f"--membind={n_fem + 1}",
        "env", f"OMP_NUM_THREADS={args.threads}",
    ] + base_cmd + ["--role", "eval", "--worker-id", str(n_fem + 1)]
    proc, log = spawn_worker(cmd, out_dir / "worker_logs", "eval")
    procs.append(proc)
    logs.append(log)

    # Run the pipeline
    n_groups = args.cases // args.group
    t_start = time.perf_counter()
    for i in range(n_groups):
        (flags_dir / f"group_{i}_ready").touch()
        # Wait for all FEM workers to finish group i
        for j in range(n_fem):
            wait_flag(flags_dir, f"fem_{i}_done_{j}", timeout=3600)
        # Wait for training to finish (if i > 0)
        if i > 0:
            wait_flag(flags_dir, f"train_{i}_done", timeout=3600)
    t_end = time.perf_counter()

    # Wait for evaluation
    wait_flag(flags_dir, "eval_done", timeout=3600)

    # Collect results
    eval_result = json.loads((flags_dir / "eval_result.json").read_text())
    fem_timings = []
    for j in range(n_fem):
        p = flags_dir / f"fem_timing_{j}.json"
        if p.exists():
            fem_timings.append(json.loads(p.read_text()))
    train_timing = json.loads((flags_dir / "train_timing_0.json").read_text())

    # Wait for all processes to exit
    for proc in procs:
        proc.wait(timeout=60)
    for log in logs:
        log.close()

    # Cleanup shared memory
    for shm in (params_shm, fields_shm, wa_shm, wb_shm, ver_shm):
        shm.close()
        shm.unlink()

    return {
        "elapsed_s": t_end - t_start,
        "n_groups": n_groups,
        "fem_timings": fem_timings,
        "train_timing": train_timing,
        "eval": eval_result,
    }


def wait_flag(flags_dir, name, timeout=3600):
    p = Path(flags_dir) / name
    t0 = time.time()
    while not p.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"timeout waiting for {name}")
        time.sleep(0.005)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fem", type=Path, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--cases", type=int, required=True)
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--holdout", type=int, default=2)
    p.add_argument("--fem-batch", type=int, default=1)
    p.add_argument("--check-every", type=int, default=8)
    p.add_argument("--n-fem-workers", type=int, default=10)
    p.add_argument("--threads", type=int, default=37)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    result = run_cpu_pipeline(args, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "cpu_pipeline.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"elapsed_s": result["elapsed_s"], "n_groups": result["n_groups"]}))


if __name__ == "__main__":
    main()
