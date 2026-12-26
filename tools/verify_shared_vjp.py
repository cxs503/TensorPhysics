"""CPU acceptance of #751 on the real TensorLBM and TensorDG solver paths.

Run one case per Linux process. See docs/infra751.md for checkout layout.
"""

import argparse
import hashlib
import inspect
import json
import os
import platform
import resource
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from tensorphysics import mixed_vjp


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_sources(root, project):
    pins = json.loads(Path(__file__).with_name("infra751_sources.json").read_text())
    pin = pins[project]
    for path, expected in pin["sha256"].items():
        if sha256(root / project / path) != expected:
            raise ValueError(f"wrong source for {project}/{path}")
    return pin


def problem(case, root):
    """Return a backend selector, variable inputs, cotangent and run parameters."""
    if case.startswith("lbm"):
        from tensorlbm import gemm_step, mixed_ad

        for module in (gemm_step, mixed_ad):
            if (
                not Path(module.__file__)
                .resolve()
                .is_relative_to(root / "TensorLBM" / "src")
            ):
                raise RuntimeError("unexpected TensorLBM import location")
        rng = torch.Generator().manual_seed(751)
        shape = (19, 8, 16, 24)
        f = (
            0.05 + 0.001 * torch.rand(shape, generator=rng, dtype=torch.float64)
        ).requires_grad_()
        p, m = gemm_step.moment_matrices(0.8, dtype=torch.float64)
        w = torch.randn(shape, generator=rng, dtype=torch.float64)
        split = case == "lbm-split"

        def select(shared):
            os.environ["TENSORLBM_VJP_BACKEND"] = "tensorphysics" if shared else "local"
            precision = "float32" if shared else "float64"
            return lambda z: gemm_step.collide_gemm(
                z, p, m, split=split, backward_precision=precision
            )

        return (
            select,
            (f,),
            w,
            {"shape": shape, "tau": 0.8, "split": split, "seed": 751},
        )

    from tensordg import differentiable, gemm

    for module in (differentiable, gemm):
        if (
            not Path(module.__file__)
            .resolve()
            .is_relative_to(root / "TensorDG" / "tensordg")
        ):
            raise RuntimeError("unexpected TensorDG import location")
    n = 64
    x = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    u = torch.zeros(n, 3, dtype=torch.float64)
    u[:, 0] = torch.sin(2 * torch.pi * x)
    speed = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    w = torch.zeros_like(u)
    w[:, 0] = torch.cos(2 * torch.pi * x) / n
    params = {"ncells": n, "degree": 2, "nsteps": 20, "dt": 0.001}

    def select(shared):
        os.environ["TENSORDG_GEMM_BACKEND"] = (
            "tensorphysics_fp32" if shared else "matmul"
        )
        return lambda z, c: differentiable.advance_advection_1d(z, speed=c, **params)

    return select, (u.requires_grad_(), speed), w, {**params, "speed": 1.0}


def probe(fn, inputs, w, expected):
    # Count actual calls outside timing. A silently ignored selector must fail.
    calls = backwards = 0
    vjp_code = inspect.unwrap(mixed_vjp._MixedMM.backward).__code__

    def count(frame, event, arg):
        nonlocal calls, backwards
        if event == "call" and frame.f_code is mixed_vjp.mixed_mm.__code__:
            if frame.f_locals["mode"] != "float32":
                raise RuntimeError("wrong shared mode")
            calls += 1
        if event == "call" and frame.f_code is vjp_code:
            if frame.f_locals["ctx"].mode != "float32":
                raise RuntimeError("wrong backward mode")
            backwards += 1

    previous = sys.getprofile()
    try:
        sys.setprofile(count)
        y = fn(*inputs)
        grad = torch.autograd.grad(y, inputs, w)
    finally:
        sys.setprofile(previous)
    if calls != expected or backwards != expected:
        raise RuntimeError(
            f"unexpected shared operator call counts {calls=} {backwards=} {expected=}"
        )
    for value in (y, *grad):
        if value.dtype != torch.float64 or not torch.isfinite(value).all():
            raise ValueError("nonfinite result or changed FP64 interface")
    return y.detach(), grad, calls, backwards


def measure(case, root, repeats):
    select, inputs, w, config = problem(case, root)
    metrics = []

    def add(name, value, unit="1", **kwargs):
        metrics.append(
            dict(name=name, value=float(value), unit=unit, kind="derived", **kwargs)
        )

    for shared, label in ((False, "native"), (True, "shared")):
        fn = select(shared)
        expected = (
            {"lbm-packed": 2, "lbm-split": 3, "dg-rk4": 80}[case] if shared else 0
        )
        y, gradients, calls, backwards = probe(fn, inputs, w, expected)
        add(label + "_mixed_vjp_calls", backwards, "calls")
        add(label + "_mixed_mm_calls", calls, "calls")
        # Probe was a warmup. Time only solver forward and VJP, no checks or profiling.
        forward, backward = [], []
        for _ in range(repeats):
            start = time.perf_counter()
            result = fn(*inputs)
            mid = time.perf_counter()
            torch.autograd.grad(result, inputs, w)
            end = time.perf_counter()
            forward.append(mid - start)
            backward.append(end - mid)
            del result
        for stage, samples in (("forward", forward), ("vjp", backward)):
            add(
                f"{label}_{stage}",
                statistics.median(samples),
                "s",
                aggregation="median",
                samples=samples,
            )
        if not shared:
            ref_y, ref_grad = y, gradients
            # Differentiate the native discrete objective along a single unit
            # direction per input. No autograd or shared operator in this check.
            fd = []
            with torch.no_grad():
                for i, g in enumerate(gradients):
                    direction = g / g.norm()
                    plus, minus = list(inputs), list(inputs)
                    plus[i] = inputs[i] + 1e-6 * direction
                    minus[i] = inputs[i] - 1e-6 * direction
                    fd.append((((fn(*plus) - fn(*minus)) * w).sum() / 2e-6, direction))
            continue
        add("forward_max_abs", (y - ref_y).abs().max())
        torch.testing.assert_close(y, ref_y, rtol=1e-12, atol=1e-12)
        cp = checkpoint(fn, *inputs, use_reentrant=False)
        cg = torch.autograd.grad(cp, inputs, w)
        torch.testing.assert_close(cp.detach(), y, rtol=0, atol=0)
        for i, (g, ref, (slope, d)) in enumerate(
            zip(gradients, ref_grad, fd, strict=True)
        ):
            torch.testing.assert_close(cg[i], g, rtol=0, atol=0)
            rel = (g - ref).norm() / ref.norm()
            fd_rel = ((g * d).sum() - slope).abs() / slope.abs()
            add(f"input_{i}_vjp_relative_l2", rel)
            add(f"input_{i}_directional_fd_relative", fd_rel)
            if not (rel <= 1e-5 and fd_rel <= 1e-5):
                raise ValueError(f"input {i} gradient error {rel=} {fd_rel=}")
        add(
            "checkpoint_vjp_max_abs",
            max((a - b).abs().max() for a, b in zip(cg, gradients)),
        )

    metrics.append(
        dict(
            name="case_peak_process_rss",
            value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            unit="B",
            kind="measured",
        )
    )
    return config, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("lbm-packed", "lbm-split", "dg-rk4"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if sys.platform != "linux" or args.repeats < 1:
        parser.error("requires Linux for RSS and at least one repetition")
    root = args.root.resolve()
    if (
        Path(mixed_vjp.__file__).resolve()
        != Path(__file__).resolve().parents[1] / "src/tensorphysics/mixed_vjp.py"
    ):
        raise RuntimeError("wrong TensorPhysics checkout")
    solver = "TensorDG" if args.case == "dg-rk4" else "TensorLBM"
    pin = check_sources(root, solver)
    torch.set_num_threads(1)
    started = datetime.now(timezone.utc)
    config, metrics = measure(args.case, root, args.repeats)
    cpu = next(
        (
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        platform.machine(),
    )
    result = {
        "schema_version": "1.1.0",
        "run_id": str(uuid.uuid4()),
        "benchmark": {"benchmark_id": "shared-vjp-cpu", "version": "1.0.0"},
        "implementation": {
            "project": "TensorPhysics",
            "revision": "sha256:" + sha256(mixed_vjp.__file__),
        },
        "workload": {
            "workload_id": args.case,
            "version": "1.0.0",
            "repetitions": args.repeats,
            "configuration": {
                **config,
                solver: pin,
                "runner_sha256": sha256(__file__),
                "fd_step": 1e-6,
                "gradient_relative_limit": 1e-5,
            },
        },
        "environment": {
            "architecture": platform.machine(),
            "os": platform.platform(),
            "cpu": cpu,
            "precision": "FP64 solver, native FP64 versus shared FP32 VJP",
            "runtime": {"python": platform.python_version()},
            "dependencies": {"torch": torch.__version__},
            "parallelism": {"torch_threads": torch.get_num_threads()},
        },
        "execution": {
            "status": "success",
            "started_at": started.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "exit_code": 0,
            "notes": "One warmup. RSS covers both paths, imports and checkpoint verification.",
        },
        "metrics": metrics,
        "validation": {
            "schema": "not_checked",
            "execution": "passed",
            "correctness": "passed",
            "reproducibility": "not_checked",
            "comparability": "not_checked",
            "details": "Discrete operator verification only. No physical validation or speedup claim.",
        },
    }
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
