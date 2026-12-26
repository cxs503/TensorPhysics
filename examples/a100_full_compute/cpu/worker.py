"""CPU NUMA worker: FEM solve, BF16 training, or FP32 evaluation.

Each worker is a separate process bound to one NUMA domain via numactl.
Workers attach to shared memory regions created by the orchestrator and
signal completion via flag files.

Weight synchronization: double-buffered. FEM workers read from the buffer
indicated by weight_version % 2. Training workers write to the other buffer
and increment weight_version. This avoids the race between FEM reading and
training writing.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def attach_shm(name, shape, dtype):
    from multiprocessing.shared_memory import SharedMemory

    shm = SharedMemory(name=name)
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return shm, arr


def wait_flag(flags_dir, name, timeout=3600):
    p = Path(flags_dir) / name
    t0 = time.time()
    while not p.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"timeout waiting for {name}")
        time.sleep(0.005)


def signal_flag(flags_dir, name):
    (Path(flags_dir) / name).touch()


def load_demo(demo_dir):
    sys.path.insert(0, str(demo_dir))
    import run as demo

    return demo


def weight_layout(model):
    """Flatten model state_dict into a 1D array with offsets."""
    keys = list(model.state_dict().keys())
    shapes = [model.state_dict()[k].shape for k in keys]
    offsets = []
    total = 0
    for s in shapes:
        offsets.append(total)
        total += int(np.prod(s))
    return keys, shapes, offsets, total


def read_weights(weights, keys, shapes, offsets):
    state = {}
    for j, k in enumerate(keys):
        off = offsets[j]
        size = int(np.prod(shapes[j]))
        state[k] = torch.from_numpy(weights[off : off + size].copy()).reshape(shapes[j])
    return state


def write_weights(weights, model, keys, shapes, offsets):
    with torch.no_grad():
        sd = model.state_dict()
        for j, k in enumerate(keys):
            off = offsets[j]
            size = int(np.prod(shapes[j]))
            weights[off : off + size] = sd[k].numpy().reshape(size)


def fem_worker(args):
    """FEM worker: solve a contiguous slice of each group (FP64)."""
    demo = load_demo(args.demo_dir)
    device = torch.device("cpu")
    mesh = demo.Elasticity(args.fem, args.n, device)

    params_shm, params = attach_shm(args.params_shm, (args.cases, 5), np.float64)
    fields_shm, fields = attach_shm(args.fields_shm, (args.cases, mesh.nd), np.float64)
    wa_shm, wa = attach_shm(args.weights_a_shm, (args.weight_total,), np.float32)
    wb_shm, wb = attach_shm(args.weights_b_shm, (args.weight_total,), np.float32)
    ver_shm, ver = attach_shm(args.version_shm, (1,), np.int64)

    model = demo.Operator(args.width).eval()
    keys, shapes, offsets, total = weight_layout(model)

    # Compute this worker's slice within each group
    n_fem = args.n_fem_workers
    base = args.group // n_fem
    extra = args.group % n_fem
    if args.worker_id < extra:
        s, e = args.worker_id * (base + 1), args.worker_id * (base + 1) + base + 1
    else:
        s, e = extra * (base + 1) + (args.worker_id - extra) * base, \
            extra * (base + 1) + (args.worker_id - extra + 1) * base

    t_start = time.perf_counter()
    for i in range(args.n_groups):
        wait_flag(args.flags_dir, f"group_{i}_ready")
        v = int(ver[0])
        wbuf = wa if v % 2 == 0 else wb
        state = read_weights(wbuf, keys, shapes, offsets)
        model.load_state_dict(state)

        lo = i * args.group
        p = torch.from_numpy(params[lo + s: lo + e].copy())
        if p.shape[0] == 0:
            signal_flag(args.flags_dir, f"fem_{i}_done_{args.worker_id}")
            continue
        guess = None
        if args.warm and i > 0:
            with torch.no_grad():
                xyz = mesh.nodes.float()
                pred = model(p.float(), xyz)
                guess = (0.01 * pred).double().reshape(len(p), -1)

        if args.fem_batch == 1:
            us = []
            for j in range(len(p)):
                u, it, rel = mesh.solve(p[j], None if guess is None else guess[j])
                us.append(u)
            u = torch.stack(us)
        else:
            u, it, rel = mesh.solve_batch(p, guess, args.check_every)

        fields[lo + s: lo + e] = u.numpy()
        signal_flag(args.flags_dir, f"fem_{i}_done_{args.worker_id}")

    t_end = time.perf_counter()
    for s in (params_shm, fields_shm, wa_shm, wb_shm, ver_shm):
        s.close()
    with open(Path(args.flags_dir) / f"fem_timing_{args.worker_id}.json", "w") as f:
        json.dump({"wall_s": t_end - t_start, "worker_id": args.worker_id}, f)


def train_worker(args):
    """Training worker: train on each group's solution (BF16)."""
    demo = load_demo(args.demo_dir)
    device = torch.device("cpu")
    mesh = demo.Elasticity(args.fem, args.n, device)

    params_shm, params = attach_shm(args.params_shm, (args.cases, 5), np.float64)
    fields_shm, fields = attach_shm(args.fields_shm, (args.cases, mesh.nd), np.float64)
    wa_shm, wa = attach_shm(args.weights_a_shm, (args.weight_total,), np.float32)
    wb_shm, wb = attach_shm(args.weights_b_shm, (args.weight_total,), np.float32)
    ver_shm, ver = attach_shm(args.version_shm, (1,), np.int64)

    model = demo.Operator(args.width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    keys, shapes, offsets, total = weight_layout(model)

    # Load initial weights from buffer A (version 0)
    state = read_weights(wa, keys, shapes, offsets)
    model.load_state_dict(state)

    t_start = time.perf_counter()
    for i in range(1, args.n_groups + 1):
        wait_flag(args.flags_dir, f"fem_{i - 1}_done")

        lo = (i - 1) * args.group
        hi = lo + args.group
        p = torch.from_numpy(params[lo:hi].copy())
        u = torch.from_numpy(fields[lo:hi].copy()).reshape(len(p), -1)

        amp = args.amp
        scale = 0.01
        xyz = mesh.nodes.float()
        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                pred = model(p.float(), xyz)
            loss = (pred.float() - u.reshape_as(pred).float() / scale).square().mean()
            loss.backward()
            opt.step()

        # Write updated weights to the other buffer, increment version
        v = int(ver[0])
        wbuf = wb if v % 2 == 0 else wa
        write_weights(wbuf, model, keys, shapes, offsets)
        ver[0] = v + 1

        signal_flag(args.flags_dir, f"train_{i}_done")

    t_end = time.perf_counter()
    for s in (params_shm, fields_shm, wa_shm, wb_shm, ver_shm):
        s.close()
    with open(Path(args.flags_dir) / f"train_timing_{args.worker_id}.json", "w") as f:
        json.dump({"wall_s": t_end - t_start, "worker_id": args.worker_id}, f)


def eval_worker(args):
    """Evaluation worker: holdout evaluation (FP32)."""
    demo = load_demo(args.demo_dir)
    device = torch.device("cpu")
    mesh = demo.Elasticity(args.fem, args.n, device)

    params_shm, params = attach_shm(args.params_shm, (args.cases, 5), np.float64)
    fields_shm, fields = attach_shm(args.fields_shm, (args.cases, mesh.nd), np.float64)
    wa_shm, wa = attach_shm(args.weights_a_shm, (args.weight_total,), np.float32)
    wb_shm, wb = attach_shm(args.weights_b_shm, (args.weight_total,), np.float32)
    ver_shm, ver = attach_shm(args.version_shm, (1,), np.int64)

    model = demo.Operator(args.width).eval()
    keys, shapes, offsets, total = weight_layout(model)

    wait_flag(args.flags_dir, f"train_{args.n_groups}_done")

    v = int(ver[0])
    wbuf = wa if v % 2 == 0 else wb
    state = read_weights(wbuf, keys, shapes, offsets)
    model.load_state_dict(state)

    test_p = demo.cases(args.holdout, args.seed + 999999, device)
    refs = [mesh.solve(p) for p in test_p]
    truth = torch.stack([r[0] for r in refs])
    with torch.no_grad():
        pred = (
            0.01
            * model(test_p.float(), mesh.nodes.float())
            .double()
            .reshape(len(test_p), -1)
        )
    errors = ((pred - truth).norm(dim=1) / truth.norm(dim=1)).tolist()
    warm = [mesh.solve(p, x) for p, x in zip(test_p, pred)]
    corrected = [float((r[0] - t).norm() / t.norm()) for r, t in zip(warm, truth)]

    result = {
        "holdout_relative_l2": errors,
        "holdout_corrected_error": corrected,
        "holdout_cold_iterations": [r[1] for r in refs],
        "holdout_warm_iterations": [r[1] for r in warm],
    }
    with open(Path(args.flags_dir) / "eval_result.json", "w") as f:
        json.dump(result, f)
    signal_flag(args.flags_dir, "eval_done")

    for s in (params_shm, fields_shm, wa_shm, wb_shm, ver_shm):
        s.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", required=True, choices=["fem", "train", "eval"])
    p.add_argument("--worker-id", type=int, required=True)
    p.add_argument("--demo-dir", type=Path, required=True)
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
    p.add_argument("--warm", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--params-shm", required=True)
    p.add_argument("--fields-shm", required=True)
    p.add_argument("--weights-a-shm", required=True)
    p.add_argument("--weights-b-shm", required=True)
    p.add_argument("--version-shm", required=True)
    p.add_argument("--weight-total", type=int, required=True)
    p.add_argument("--flags-dir", type=Path, required=True)
    p.add_argument("--n-fem-workers", type=int, default=10)
    args = p.parse_args()
    args.n_groups = args.cases // args.group

    if args.role == "fem":
        fem_worker(args)
    elif args.role == "train":
        train_worker(args)
    elif args.role == "eval":
        eval_worker(args)


if __name__ == "__main__":
    main()
