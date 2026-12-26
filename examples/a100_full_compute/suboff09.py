"""A100-09. Short-horizon SUBOFF VJP screening, not a drag validation."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from statistics import median

import torch
from acceptance import check as check_gpu_acceptance
from acceptance import resolve as resolve_acceptance
from tensorlbm import suboff_ad as lbm

# Only collision matrix VJPs differ. Forward, geometry and probe remain FP64.
LIMIT = {"float64": 1e-5, "float32": 1e-5, "bfloat16": 1e-2}
PIN = "ed45e78a3b1376480ed46f7191f2998481976c4f"
FILES = {
    "suboff_ad.py": "f4c1342b33902a30b6d9e1f8ca9284922353a9b7614fa4925c414f8197ced9a9",
    "gemm_step.py": "b0114d0398b6a35bd0ddafa081670242a0e10081364c4442f01aaab0d1749c3f",
    "mixed_ad.py": "63273de9151c1e9c9d46cbbdb59bd85e19802a74c3838dbe9999ad81f4b71218",
}


def check_source():
    if os.getenv("TENSORLBM_VJP_BACKEND", "local") != "local":
        raise RuntimeError("A100-09 requires TensorLBM's local mixed_mm backend")
    for name, expected in FILES.items():
        path = Path(lbm.__file__).with_name(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected {name}. Check out TensorLBM {PIN}")


def evaluate(cfg, delta=0.0):
    """Single fresh geometry. Nonzero offsets evaluate the FP64 primal only."""
    cuda = cfg.device == "cuda"

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    geom = lbm.SuboffAdGeometry(
        cfg.grid, {"l_over_d_mult": 1.0 + delta}, device=cfg.device, dtype=cfg.dt
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = clock()
    with torch.set_grad_enabled(delta == 0):
        run = lbm.suboff_bare_hull_rollout(geom, cfg)
        loss = lbm.suboff_drag_loss(run, cfg)
        if loss.device.type != cfg.device or loss.dtype != torch.float64:
            raise RuntimeError("Unexpected forward precision or device")
        if delta:
            return float(loss)
        mid = clock()
        loss.backward()
        end = clock()
    grad = float(geom.params.l_over_d_mult.grad)
    cd = float(loss.detach())
    if not (math.isfinite(grad) and math.isfinite(cd)):
        raise ArithmeticError("Nonfinite SUBOFF result")
    return {
        "cd": cd,
        "gradient": grad,
        "forward_s": mid - start,
        "backward_s": end - mid,
        "total_s": end - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
    }


def benchmark(
    device="cpu",
    L=8,
    steps=3,
    repeats=1,
    modes="float64,float32",
    re=1000.0,
    acceptance=None,
):
    modes = modes.split(",")
    if (
        len(modes) < 2
        or modes[0] != "float64"
        or len(set(modes)) != len(modes)
        or set(modes) - LIMIT.keys()
    ):
        raise ValueError("Specify float64 first and at least one distinct mixed VJP")
    if min(L, steps, repeats) < 1 or not math.isfinite(re) or re <= 0:
        raise ValueError("L, steps, repeats and Reynolds number must be positive")
    if device not in ("cuda", "cpu") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise RuntimeError("Requested device unavailable")
    acceptance = resolve_acceptance(acceptance)
    gpu_total = None
    if device == "cuda":
        info = torch.cuda.get_device_properties(0)
        gpu_total = info.total_memory
        check_gpu_acceptance(
            acceptance, info.name, gpu_total, torch.cuda.device_count()
        )
    if "bfloat16" in modes and (device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 VJP requires CUDA with BF16 support")
    if device == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("TF32 must be disabled for FP32 comparison")
    check_source()
    cfg = {
        mode: lbm.SuboffAdConfig(
            L=L,
            n_steps=steps,
            re=re,
            device=device,
            dtype="float64",
            backward_precision=mode,
            checkpoint=device == "cuda",
        )
        for mode in modes
    }
    fp = cfg["float64"]
    probes = []
    for h in (1e-4, 5e-5):
        plus, minus = evaluate(fp, h), evaluate(fp, -h)
        fd = (plus - minus) / (2 * h)
        if not math.isfinite(fd) or abs(fd) < 1e-10:
            raise ArithmeticError("Invalid or unresolved FD sensitivity")
        probes.append({"h": h, "cd_plus": plus, "cd_minus": minus, "gradient": fd})

    for mode in modes:
        evaluate(cfg[mode])  # warm up each backend outside timed pairs
    pairs = []
    for i in range(repeats):
        order = modes if i % 2 == 0 else modes[::-1]
        rows = {m: evaluate(cfg[m]) for m in order}
        ref = rows["float64"]
        for mode, row in rows.items():
            row["cd_abs_error"] = abs(row["cd"] - ref["cd"])
            row["vs_fp64"] = abs(row["gradient"] - ref["gradient"]) / max(
                abs(ref["gradient"]), 1e-10
            )
            row["vs_fd"] = max(abs(row["gradient"] / p["gradient"] - 1) for p in probes)
            row["passed"] = (
                row["cd_abs_error"] <= 1e-12
                and max(row["vs_fp64"], row["vs_fd"]) <= LIMIT[mode]
            )
        pairs.append(rows)
    passed = all(r["passed"] for pair in pairs for r in pair.values())
    summary = {}
    for mode in modes:
        rows = [p[mode] for p in pairs]
        summary[mode] = {
            "median_s": median(r["total_s"] for r in rows),
            "worst_vs_fd": max(r["vs_fd"] for r in rows),
            "worst_vs_fp64": max(r["vs_fp64"] for r in rows),
            "passed": all(r["passed"] for r in rows),
        }
        if passed and repeats >= 5 and mode != "float64":
            summary[mode]["paired_median_fp64_over_mode"] = median(
                pair["float64"]["total_s"] / pair[mode]["total_s"] for pair in pairs
            )
    return {
        "case": "A100-09",
        "passed": passed,
        "device": device,
        "acceptance_mode": acceptance,
        "gpu_total_memory_bytes": gpu_total,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "tensorlbm_pin": PIN,
        "checked_sha256": FILES,
        "precision_limits": LIMIT,
        "L": L,
        "steps": steps,
        "re": re,
        "tau": fp.tau,
        "checkpoint": fp.checkpoint,
        "repeats": repeats,
        "modes": modes,
        "finite_differences": probes,
        "summary": summary,
        "pairs": pairs,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--acceptance",
        choices=("strict-80g", "explore-40g"),
        default=None,
        help="hardware gate (default strict-80g, or $A100_ACCEPTANCE)",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--modes", default="float64,float32")
    p.add_argument("--re", type=float, default=1000.0)
    args = vars(p.parse_args())
    output = args.pop("output")
    if output.exists():
        p.error("use a fresh evidence path")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = benchmark(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["summary"]))
    if not result["passed"]:
        raise SystemExit("SUBOFF precision gate failed")


if __name__ == "__main__":
    main()
