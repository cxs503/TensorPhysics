#!/usr/bin/env python3
"""TP-MIXED-VJP-GATE-L40L60 workload (HPC agenda AG-03).

Runs the mixed-precision VJP admission gate on the SUBOFF hull trajectory:
for each L in {8, 40, 60} (steps {3, 10, 10}) and 5 repeats, runs the FP64
reference forward, the float64 centred finite difference, and the fp32/bf16
mixed-precision VJP; applies the gate; writes ``metrics.json`` with keys
``<metric>::<scope>`` (scope = l8 / l40 / l60) and per-repeat evidence under
``evidence/``.

CPU runner: the bf16 VJP uses the CPU fallback ``mixed_mm_bf16_cpu`` (the CUDA
``out_dtype=float32`` accumulation is not available on CPU in the installed
torch release); the FP64 forward is held fixed in every precision mode.

Phases (for CPU runners where a full (L, repeat) exceeds the command budget):
  ``--phase fwd``        FP64 reference forward only -> ``_fwd.json``
  ``--phase fd``         float64 centred FD only      -> ``_fd.json``
  ``--phase vjp``        fp32/bf16 VJP + gate against the saved fwd/fd
                         -> full ``_r<repeat>.json`` + ``metrics.json``
  ``--phase reference``  fwd + fd in one process (fast scopes)
  ``--phase all``        everything in one process (default)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import tensorlbm.gemm_step as gs
import tensorlbm.suboff_ad as lbm
from tensorphysics.mixed_vjp import (
    FP64_FORWARD_TOL,
    GRAD_TOL,
    mixed_mm_bf16_cpu,
    vjp_admission_gate,
)

# --- CPU bf16 VJP fallback: route tensorlbm's mixed_mm bf16-on-CPU to the
# --- TensorPhysics CPU fallback (the CUDA out_dtype path is unchanged).
_ORIG_MIXED_MM = gs.mixed_mm


def _patched_mixed_mm(a, x, mode="float64"):
    if mode == "bfloat16" and x.device.type == "cpu":
        return mixed_mm_bf16_cpu(a, x)
    return _ORIG_MIXED_MM(a, x, mode)


gs.mixed_mm = _patched_mixed_mm

LENGTHS = {"l8": 8, "l40": 40, "l60": 60}
STEPS = {"l8": 3, "l40": 10, "l60": 10}
REPEATS = 5
FD_HS = (1e-4, 5e-5)
NEGCTL_PERTURB = 0.05  # deterministic 5% perturbation of the VJP output


def _cfg(L, steps, mode):
    return lbm.SuboffAdConfig(
        L=L, n_steps=steps, re=1000.0, device="cpu", dtype="float64",
        backward_precision=mode, checkpoint=False,
    )


def evaluate(cfg, delta=0.0):
    """One fresh SUBOFF run; ``delta != 0`` evaluates the FP64 primal only."""
    geom = lbm.SuboffAdGeometry(
        cfg.grid, {"l_over_d_mult": 1.0 + delta}, device="cpu", dtype=cfg.dt
    )
    with torch.set_grad_enabled(delta == 0):
        run = lbm.suboff_bare_hull_rollout(geom, cfg)
        loss = lbm.suboff_drag_loss(run, cfg)
        if delta:
            return float(loss)
        loss.backward()
    return float(loss), float(geom.params.l_over_d_mult.grad)


def run_fwd(scope, repeat):
    """Phase 'fwd': FP64 reference forward (cd_fp64, grad_fp64)."""
    L = LENGTHS[scope]
    steps = STEPS[scope]
    cd_fp64, grad_fp64 = evaluate(_cfg(L, steps, "float64"))
    return {"scope": scope, "repeat": repeat, "cd_fp64": cd_fp64,
            "grad_fp64": grad_fp64}


def run_fd(scope, repeat):
    """Phase 'fd': float64 centred finite difference (two h, cross-checked)."""
    L = LENGTHS[scope]
    steps = STEPS[scope]
    cfg64 = _cfg(L, steps, "float64")
    probes = []
    for h in FD_HS:
        plus = evaluate(cfg64, h)
        minus = evaluate(cfg64, -h)
        fd = (plus - minus) / (2 * h)
        if not math.isfinite(fd) or abs(fd) < 1e-10:
            raise ArithmeticError("Invalid or unresolved FD sensitivity")
        probes.append(fd)
    return {"scope": scope, "repeat": repeat, "fd": probes}


def run_vjp(scope, repeat, fwd, fd):
    """Phase 'vjp': fp32/bf16 VJP + gate against the saved fwd/fd reference."""
    L = LENGTHS[scope]
    steps = STEPS[scope]
    cd_fp64 = fwd["cd_fp64"]
    grad_fp64 = fwd["grad_fp64"]
    probes = fd["fd"]
    t0 = time.perf_counter()
    rows = {}
    for mode in ("float32", "bfloat16"):
        cd, grad = evaluate(_cfg(L, steps, mode))
        rows[mode] = {"cd": cd, "gradient": grad}
    t1 = time.perf_counter()

    fp64_forward_diff = max(
        abs(rows[m]["cd"] - cd_fp64) / max(abs(cd_fp64), 1e-10) for m in rows
    )
    grad_rel = {
        m: max(abs(rows[m]["gradient"] / p - 1) for p in probes)
        for m in ("float32", "bfloat16")
    }
    grad_rel["float64"] = max(abs(grad_fp64 / p - 1) for p in probes)

    gate = {}
    for m in ("float64", "float32", "bfloat16"):
        admitted, reasons = vjp_admission_gate(fp64_forward_diff, grad_rel[m], m)
        gate[m] = {"admitted": bool(admitted), "reasons": reasons}

    # Negative control: deterministic 5% perturbation of the bf16 VJP output,
    # identical across repeats; the gate must reject it.
    grad_corrupted = rows["bfloat16"]["gradient"] * (1 + NEGCTL_PERTURB)
    err_corrupted = max(abs(grad_corrupted / p - 1) for p in probes)
    admitted_negctl, _ = vjp_admission_gate(
        fp64_forward_diff, err_corrupted, "bfloat16"
    )
    negative_control_rejected = 0.0 if admitted_negctl else 1.0

    return {
        "scope": scope,
        "repeat": repeat,
        "L": L,
        "steps": steps,
        "cd_fp64": cd_fp64,
        "grad_fp64": grad_fp64,
        "fd": probes,
        "fp64_forward_diff": fp64_forward_diff,
        "grad_rel_error_bf16_vs_centred_fd": grad_rel["bfloat16"],
        "grad_rel_error_fp32_vs_centred_fd": grad_rel["float32"],
        "grad_rel_error_fp64_vs_centred_fd": grad_rel["float64"],
        "negative_control_rejected": negative_control_rejected,
        "negative_control_err_vs_fd": err_corrupted,
        "gate": gate,
        "wall_s": t1 - t0,
    }


def _write_metrics(ev_dir, scopes, out):
    """Aggregate per the spec (max over repeats for errors, min for negctl)
    over ALL evidence files present for the scopes."""
    metrics = {}
    for scope in scopes:
        rows = []
        for repeat in range(REPEATS):
            p = ev_dir / f"{scope}_r{repeat}.json"
            if p.exists():
                rows.append(json.loads(p.read_text()))
        if not rows:
            continue
        metrics[f"grad_rel_error_bf16_vs_centred_fd::{scope}"] = max(
            r["grad_rel_error_bf16_vs_centred_fd"] for r in rows
        )
        metrics[f"grad_rel_error_fp32_vs_centred_fd::{scope}"] = max(
            r["grad_rel_error_fp32_vs_centred_fd"] for r in rows
        )
        metrics[f"fp64_forward_diff::{scope}"] = max(
            r["fp64_forward_diff"] for r in rows
        )
        metrics[f"negative_control_rejected::{scope}"] = min(
            r["negative_control_rejected"] for r in rows
        )
    out.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print("metrics written:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="metrics.json", help="metrics output path")
    ap.add_argument("--evidence-dir", default="evidence", help="evidence output dir")
    ap.add_argument("--threads", type=int, default=32, help="torch CPU threads")
    ap.add_argument("--scopes", default="l8,l40,l60", help="comma-separated scopes")
    ap.add_argument("--repeats", type=int, default=REPEATS, help="repeats per scope")
    ap.add_argument(
        "--start-repeat", type=int, default=0,
        help="first repeat index (for per-repeat CPU invocations)",
    )
    ap.add_argument(
        "--phase", default="all",
        choices=("all", "reference", "fwd", "fd", "vjp"),
        help="fwd = FP64 fwd only; fd = centred FD only; vjp = fp32/bf16 VJP "
             "+ gate against the saved fwd/fd; reference = fwd+fd; all = all",
    )
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False

    out = Path(args.out)
    ev_dir = Path(args.evidence_dir)
    ev_dir.mkdir(parents=True, exist_ok=True)
    if out.exists() and args.phase not in ("reference", "fwd", "fd"):
        raise SystemExit(f"refusing to overwrite {out}")

    scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
    rng = range(args.start_repeat, args.start_repeat + args.repeats)

    if args.phase in ("fwd", "reference", "all"):
        for scope in scopes:
            for repeat in rng:
                fwd = run_fwd(scope, repeat)
                (ev_dir / f"{scope}_r{repeat}_fwd.json").write_text(
                    json.dumps(fwd, indent=2, allow_nan=False) + "\n"
                )
                print(f"{scope} r{repeat} fwd: cd={fwd['cd_fp64']:.6f}", flush=True)

    if args.phase in ("fd", "reference", "all"):
        for scope in scopes:
            for repeat in rng:
                fd = run_fd(scope, repeat)
                (ev_dir / f"{scope}_r{repeat}_fd.json").write_text(
                    json.dumps(fd, indent=2, allow_nan=False) + "\n"
                )
                print(f"{scope} r{repeat} fd: {fd['fd'][0]:.6f}", flush=True)

    if args.phase in ("vjp", "all"):
        for scope in scopes:
            for repeat in rng:
                fwd_p = ev_dir / f"{scope}_r{repeat}_fwd.json"
                fd_p = ev_dir / f"{scope}_r{repeat}_fd.json"
                if not (fwd_p.exists() and fd_p.exists()):
                    raise SystemExit(
                        f"missing fwd/fd reference for {scope} r{repeat}; "
                        f"run --phase fwd and --phase fd first"
                    )
                fwd = json.loads(fwd_p.read_text())
                fd = json.loads(fd_p.read_text())
                row = run_vjp(scope, repeat, fwd, fd)
                (ev_dir / f"{scope}_r{repeat}.json").write_text(
                    json.dumps(row, indent=2, allow_nan=False) + "\n"
                )
                print(f"{scope} r{repeat}: "
                      f"bf16={row['grad_rel_error_bf16_vs_centred_fd']:.4e} "
                      f"fp32={row['grad_rel_error_fp32_vs_centred_fd']:.4e} "
                      f"fwd={row['fp64_forward_diff']:.1e} "
                      f"negctl={row['negative_control_rejected']:.0f} "
                      f"({row['wall_s']:.1f}s)", flush=True)

    if args.phase in ("vjp", "all"):
        _write_metrics(ev_dir, scopes, out)


if __name__ == "__main__":
    main()
