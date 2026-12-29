#!/usr/bin/env python3
"""Diagnose bf16 VJP error growth on prefix SUBOFF rollouts.

The frozen admission workload is not modified.  This script reuses its public
configuration and finite-difference convention, but evaluates every prefix of a
10-step rollout so that error growth can be attributed to four isolated
backward-precision boundaries:

* ``gemm_operand_rounding``: bf16 operands with FP32 GEMM accumulation;
* ``migration_accumulation``: bf16 rounding of the streaming-adjoint state;
* ``force_reduction``: bf16 rounding of the force-reduction adjoint;
* ``time_accumulation``: bf16 rounding at the temporal-mean adjoint boundary.

``baseline_bf16`` is the unmodified CPU fallback.  Every diagnostic mode keeps
the FP64 forward; only the named backward boundary is rounded.  Results are
written as JSON and a compact Markdown table is printed.
"""
import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import tensorlbm.gemm_step as gs
import tensorlbm.suboff_ad as lbm
from tensorlbm.autograd_path import C3D
from tensorphysics.mixed_vjp import mixed_mm_bf16_cpu

_ORIG_MIXED_MM = gs.mixed_mm
_ORIG_STREAM_BACKWARD = gs._SoftStreamStep.backward
_ORIG_FORCE = lbm.obstacle_force
_ORIG_LOSS = lbm.suboff_drag_loss
_FD_HS = (1e-4, 5e-5)
_MODES = (
    "baseline_bf16",
    "gemm_operand_rounding",
    "migration_accumulation",
    "force_reduction",
    "time_accumulation",
)


def _cfg(L, steps, mode):
    return lbm.SuboffAdConfig(
        L=L, n_steps=steps, re=1000.0, device="cpu", dtype="float64",
        backward_precision=mode, checkpoint=False,
    )


def _geom(cfg, delta=0.0):
    return lbm.SuboffAdGeometry(
        cfg.grid, {"l_over_d_mult": 1.0 + delta}, device="cpu", dtype=cfg.dt
    )


def _round_bf16(x):
    return x.bfloat16().to(x.dtype)


class _OperandRoundingMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        dx = torch.mm(a.T.bfloat16().float(), g.bfloat16().float())
        return None, dx.double(), None


class _ForceReductionBf16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f_probe, mask):
        ctx.save_for_backward(f_probe, mask)
        c = C3D.to(device=f_probe.device, dtype=f_probe.dtype)
        momentum = (f_probe * mask.to(dtype=f_probe.dtype)).sum(dim=(1, 2, 3))
        return 2.0 * torch.matmul(momentum, c)

    @staticmethod
    def backward(ctx, g):
        f_probe, mask = ctx.saved_tensors
        c = C3D.to(device=f_probe.device, dtype=f_probe.dtype)
        g_momentum = 2.0 * torch.matmul(c, g)
        gf = g_momentum[:, None, None, None] * mask.to(dtype=f_probe.dtype)[None]
        gm = (f_probe * g_momentum[:, None, None, None]).sum(dim=0)
        return _round_bf16(gf), _round_bf16(gm)


class _TimeAccumulationBf16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, probes, weight, norm):
        ctx.save_for_backward(probes, weight)
        ctx.norm = norm
        solid = 1.0 - weight
        fx = torch.stack([_ORIG_FORCE(p, solid)[0] for p in probes]).mean()
        return norm * fx

    @staticmethod
    def backward(ctx, g):
        saved = ctx.saved_tensors
        probes, weight = saved
        n = probes.shape[0]
        solid = 1.0 - weight
        c = C3D.to(device=weight.device, dtype=weight.dtype)
        g_force = torch.stack((g * ctx.norm / n, g.new_zeros(()), g.new_zeros(())))
        g_momentum = 2.0 * torch.matmul(c, g_force)
        g_probes = _round_bf16(
            g_momentum[None, :, None, None, None] * solid[None, None]
        ).expand_as(probes)
        g_solid = torch.zeros_like(weight)
        g_solid = g_solid + (probes * g_momentum[None, :, None, None, None]).sum(dim=(0, 1))
        return g_probes, _round_bf16(-g_solid), None


@contextlib.contextmanager
def _mode_patch(mode):
    if mode == "baseline_bf16":
        def mixed_mm(a, x, precision="float64"):
            if precision == "bfloat16" and x.device.type == "cpu":
                return mixed_mm_bf16_cpu(a, x)
            return _ORIG_MIXED_MM(a, x, precision)
        gs.mixed_mm = mixed_mm
        try:
            yield
        finally:
            gs.mixed_mm = _ORIG_MIXED_MM
        return

    if mode == "gemm_operand_rounding":
        def mixed_mm(a, x, precision="float64"):
            if precision == "bfloat16" and x.device.type == "cpu":
                return _OperandRoundingMM.apply(a, x)
            return _ORIG_MIXED_MM(a, x, precision)
        gs.mixed_mm = mixed_mm
        try:
            yield
        finally:
            gs.mixed_mm = _ORIG_MIXED_MM
        return

    gs.mixed_mm = _ORIG_MIXED_MM
    if mode == "migration_accumulation":
        def stream_backward(ctx, *grads):
            out = _ORIG_STREAM_BACKWARD(ctx, *grads)
            return tuple(
                _round_bf16(v) if i in (0, 1) and v is not None else v
                for i, v in enumerate(out)
            )
        gs._SoftStreamStep.backward = stream_backward
        try:
            yield
        finally:
            gs._SoftStreamStep.backward = _ORIG_STREAM_BACKWARD
        return

    if mode == "force_reduction":
        lbm.obstacle_force = _ForceReductionBf16.apply
        try:
            yield
        finally:
            lbm.obstacle_force = _ORIG_FORCE
        return

    if mode == "time_accumulation":
        def drag_loss(run, cfg=None):
            cfg = cfg or lbm.SuboffAdConfig()
            norm = cfg.drag_coefficient(torch.ones((), dtype=run.weight.dtype))
            return _TimeAccumulationBf16.apply(torch.stack(run.probes), run.weight, norm)
        lbm.suboff_drag_loss = drag_loss
        try:
            yield
        finally:
            lbm.suboff_drag_loss = _ORIG_LOSS
        return

    raise ValueError(mode)


def _prefix_losses(cfg, delta=0.0, grad=False):
    geom = _geom(cfg, delta)
    with torch.set_grad_enabled(grad):
        run = lbm.suboff_bare_hull_rollout(geom, cfg)
        if not grad:
            solid = 1.0 - run.weight
            forces = [lbm.obstacle_force(p, solid)[0] for p in run.probes]
            return [
                float(cfg.drag_coefficient(torch.stack(forces[:k]).mean()))
                for k in range(1, len(forces) + 1)
            ]
        return geom, run


def _fd_reference(cfg):
    probes = []
    for h in _FD_HS:
        plus = _prefix_losses(cfg, h, grad=False)
        minus = _prefix_losses(cfg, -h, grad=False)
        probes.append([(p - m) / (2.0 * h) for p, m in zip(plus, minus)])
    fd = []
    for k in range(cfg.n_steps):
        vals = [p[k] for p in probes]
        if not all(torch.isfinite(torch.tensor(v)) for v in vals) or min(abs(v) for v in vals) < 1e-10:
            raise ArithmeticError("invalid or unresolved finite difference")
        fd.append(vals)
    return fd


def _gradients(cfg, mode):
    with _mode_patch(mode):
        geom, run = _prefix_losses(cfg, grad=True)
        param = geom.params.l_over_d_mult
        rows = []
        for k in range(1, cfg.n_steps + 1):
            loss = lbm.suboff_drag_loss(
                lbm.SuboffAdResult(run.f, run.probes[:k], run.weight), cfg
            )
            (grad,) = torch.autograd.grad(loss, param, retain_graph=k < cfg.n_steps)
            rows.append(float(grad))
        return rows


def diagnose_length(L, steps, modes):
    cfg_ref = _cfg(L, steps, "float64")
    t0 = time.perf_counter()
    fd = _fd_reference(cfg_ref)
    ref = _gradients(cfg_ref, "float64") if "float64_autograd" in modes else None
    result = {
        "L": L,
        "steps": steps,
        "finite_difference_h": list(_FD_HS),
        "fd": fd,
        "modes": {},
    }
    if ref is not None:
        result["float64_autograd"] = ref
    for mode in modes:
        if mode == "float64_autograd":
            continue
        cfg = _cfg(L, steps, "bfloat16" if mode in ("baseline_bf16", "gemm_operand_rounding") else "float64")
        t_mode = time.perf_counter()
        grads = _gradients(cfg, mode)
        errors = [max(abs(g / p - 1.0) for p in probes) for g, probes in zip(grads, fd)]
        result["modes"][mode] = {
            "gradients": grads,
            "relative_error_vs_fd": errors,
            "wall_s": time.perf_counter() - t_mode,
        }
    result["wall_s"] = time.perf_counter() - t0
    return result


def _markdown(result):
    modes = [m for m in _MODES if m in result["modes"]]
    lines = [
        f"### L={result['L']}",
        "",
        "| step | " + " | ".join(modes) + " |",
        "|---:|" + "---:|" * len(modes),
    ]
    for k in range(result["steps"]):
        vals = [result["modes"][m]["relative_error_vs_fd"][k] for m in modes]
        lines.append(f"| {k + 1} | " + " | ".join(f"{v:.3e}" for v in vals) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lengths", default="10,20,30,40")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--output", required=True)
    ap.add_argument("--modes", default=",".join(_MODES))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = set(modes) - set(_MODES) - {"float64_autograd"}
    if unknown:
        raise SystemExit(f"unknown modes: {sorted(unknown)}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": "TP-MIXED-VJP-GATE-L40L60",
        "anchor": "C3-AD-BF16-L40",
        "runtime": "CPU runner; torch bf16 mm with bf16 output for baseline",
        "steps": args.steps,
        "threads": args.threads,
        "bf16_options": os.environ.get("TENSORPHYSICS_BF16_VJP_OPTIONS", ""),
        "results": [],
    }
    for L in (int(x) for x in args.lengths.split(",")):
        result = diagnose_length(L, args.steps, modes)
        payload["results"].append(result)
        out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print(_markdown(result), flush=True)
        print(f"L={L} wall_s={result['wall_s']:.1f}", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
