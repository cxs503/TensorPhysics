#!/usr/bin/env python3
"""W1-AG-01O stage-level profiling: attribute the shared-module vs native step gap.

For each of the three scopes (tensorlbm / tensordg / tensorfvm) this script
decomposes the ``_stage`` cost (one forward plus one VJP on a fresh
``clone().requires_grad_(True)`` leaf, the measurement protocol of
``measure.py``) into:

* ``clone`` -- ``x.clone().requires_grad_(True)`` (leaf setup, common to both paths);
* ``fwd_math`` -- the forward kernel under ``no_grad`` (the pure-math floor);
* ``bwd_math`` -- the VJP kernel under ``no_grad`` (the pure-math floor);
* ``fwd`` -- ``fn(leaf)`` with autograd, leaf pre-built (native / module);
* ``bwd`` -- ``torch.autograd.grad(y, leaf, g)`` with autograd, graph pre-built
  (native / module; the graph is rebuilt per sample, only the grad call is timed);
* ``stage`` -- the full ``_stage`` (native / module).

Each quantity is the median over ``N_SAMPLES`` (>= 200) timed samples after a
warm-up, so the ``fwd - fwd_math`` / ``bwd - bwd_math`` / ``stage - (clone +
fwd_math + bwd_math)`` residuals are the autograd / Python-Function wrapper
overheads that the optimization must cut.  A ``torch.profiler`` pass on one
representative ``_stage`` per path is included as a cross-check of the manual
decomposition (the manual medians are the authority).

The native paths are the pinned sibling commits, extracted read-only via
``git archive`` (same as ``measure.py``); no sibling working tree is modified.
All computation is CPU, FP64.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure as M  # noqa: E402  (reuses builders / pins / extraction)

N_SAMPLES = 200
N_WARMUP = 10


# --------------------------------------------------------------------------- #
# raw (no_grad) forward / VJP kernels -- the pure-math floor per scope
# --------------------------------------------------------------------------- #
def _raw_fwd_fvm(matrix, x):
    return torch.bmm(matrix, x)


def _raw_bwd_fvm(matrix, g):
    return torch.bmm(matrix.transpose(1, 2), g)


def _raw_fwd_lbm(f, P, M):
    q = f.shape[0]
    f2 = f.reshape(19, -1)
    rho_j = torch.mm(P, f2)
    jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
    k = torch.stack([jx * jx, jy * jy, jz * jz,
                     jx * jy, jx * jz, jy * jz]) / rho_j[0]
    return (f2 * M[0, 0] + torch.mm(M[:, 19:23], rho_j)
            + torch.mm(M[:, 23:], k)).reshape(f.shape)


def _raw_bwd_lbm(f, P, M, g):
    f2 = f.reshape(19, -1)
    rho_j = torch.mm(P, f2)
    jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
    k = torch.stack([jx * jx, jy * jy, jz * jz,
                     jx * jy, jx * jz, jy * jz]) / rho_j[0]
    g2 = g.reshape(f2.shape)
    rho = rho_j[0]
    g_rho_j = torch.mm(M[:, 19:23].T, g2)
    g_k = torch.mm(M[:, 23:].T, g2)
    g_q = g_k / rho
    g_rho_div = -(g_k * k).sum(0) / rho
    g_jx = 2.0 * jx * g_q[0] + jy * g_q[3] + jz * g_q[4]
    g_jy = 2.0 * jy * g_q[1] + jx * g_q[3] + jz * g_q[5]
    g_jz = 2.0 * jz * g_q[2] + jx * g_q[4] + jy * g_q[5]
    g_rho_j = g_rho_j + torch.stack([g_rho_div, g_jx, g_jy, g_jz])
    return (M[0, 0] * g2 + torch.mm(P.T, g_rho_j)).reshape(f.shape)


def _raw_fwd_dg(values, operator):
    return (values.reshape(-1, operator.shape[1]) @ operator.T).reshape(
        *values.shape[:-1], operator.shape[0])


def _raw_bwd_dg(values, operator, g):
    grad = g.reshape(-1, operator.shape[0])
    return (grad @ operator).reshape_as(values)


RAW = {
    "tensorlbm": (_raw_fwd_lbm, _raw_bwd_lbm),
    "tensordg": (_raw_fwd_dg, _raw_bwd_dg),
    "tensorfvm": (_raw_fwd_fvm, _raw_bwd_fvm),
}


# --------------------------------------------------------------------------- #
# timing helpers
# --------------------------------------------------------------------------- #
def _median(fn, n=N_SAMPLES, warmup=N_WARMUP):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def _stage(fn, x, g):
    leaf = x.clone().requires_grad_(True)
    y = fn(leaf)
    return torch.autograd.grad(y, leaf, g)[0]


def _closure_constants(fn):
    """Extract the constant tensor operands captured by a builder closure."""
    return [c.cell_contents for c in fn.__closure__
            if isinstance(c.cell_contents, torch.Tensor)]


def profile_scope(scope: str, n: int = N_SAMPLES) -> dict:
    native_root = M._extract_native(scope)
    for cand in (native_root / "src", native_root):
        if (cand / M.PINS[scope][2].split("/")[-1]).is_dir():
            sys.path.insert(0, str(cand))
            break
    sys.path.insert(0, str(M.WORKTREE_SRC))

    module_fn, native_fn, x, g, shapes = M.BUILDERS[scope]()
    raw_fwd, raw_bwd = RAW[scope]

    # constant operands captured by the builder closures
    if scope == "tensorfvm":
        (matrix,) = _closure_constants(module_fn)
        raw_fwd_f = lambda v: _raw_fwd_fvm(matrix, v)  # noqa: E731
        raw_bwd_f = lambda: _raw_bwd_fvm(matrix, g)  # noqa: E731
    elif scope == "tensorlbm":
        consts = _closure_constants(module_fn)
        P = next(c for c in consts if c.shape == (4, 19))
        Mmat = next(c for c in consts if c.shape == (19, 29))
        raw_fwd_f = lambda v: _raw_fwd_lbm(v, P, Mmat)  # noqa: E731
        raw_bwd_f = lambda: _raw_bwd_lbm(x, P, Mmat, g)  # noqa: E731
    else:  # tensordg
        (operator,) = _closure_constants(module_fn)
        raw_fwd_f = lambda v: _raw_fwd_dg(v, operator)  # noqa: E731
        raw_bwd_f = lambda: _raw_bwd_dg(x, operator, g)  # noqa: E731

    def do_clone():
        return x.clone().requires_grad_(True)

    def do_fwd_math():
        with torch.no_grad():
            return raw_fwd_f(x)

    def do_bwd_math():
        with torch.no_grad():
            return raw_bwd_f()

    def _time_fwd(fn):
        leaf = x.clone().requires_grad_(True)
        t0 = time.perf_counter()
        y = fn(leaf)
        return time.perf_counter() - t0

    def _time_bwd(fn):
        leaf = x.clone().requires_grad_(True)
        y = fn(leaf)
        t0 = time.perf_counter()
        gv = torch.autograd.grad(y, leaf, g)[0]
        return time.perf_counter() - t0

    def _time_stage(fn):
        t0 = time.perf_counter()
        leaf = x.clone().requires_grad_(True)
        y = fn(leaf)
        gv = torch.autograd.grad(y, leaf, g)[0]
        return time.perf_counter() - t0

    t_clone = _median(do_clone, n)
    t_fwd_math = _median(do_fwd_math, n)
    t_bwd_math = _median(do_bwd_math, n)
    t_fwd_native = _median(lambda: _time_fwd(native_fn), n)
    t_bwd_native = _median(lambda: _time_bwd(native_fn), n)
    t_fwd_module = _median(lambda: _time_fwd(module_fn), n)
    t_bwd_module = _median(lambda: _time_bwd(module_fn), n)
    t_stage_native = _median(lambda: _time_stage(native_fn), n)
    t_stage_module = _median(lambda: _time_stage(module_fn), n)

    # torch.profiler cross-check on one representative stage per path
    prof = {}
    for label, fn in (("native", native_fn), ("module", module_fn)):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
            for _ in range(5):
                _stage(fn, x, g)
        key_events = {}
        for ev in p.key_averages():
            if ev.key in ("bmm", "mm", "clone", "autograd::engine::evaluate_function",
                          "PythonOp", "aten::bmm", "aten::mm", "aten::clone"):
                key_events[ev.key] = ev.self_cpu_time_total
        prof[label] = key_events

    return {
        "scope": scope,
        "shapes": shapes,
        "n_samples": n,
        "medians_s": {
            "clone": t_clone,
            "fwd_math": t_fwd_math,
            "bwd_math": t_bwd_math,
            "fwd_native": t_fwd_native,
            "bwd_native": t_bwd_native,
            "fwd_module": t_fwd_module,
            "bwd_module": t_bwd_module,
            "stage_native": t_stage_native,
            "stage_module": t_stage_module,
        },
        "residuals_s": {
            "fwd_wrapper_native": t_fwd_native - t_fwd_math,
            "bwd_wrapper_native": t_bwd_native - t_bwd_math,
            "fwd_wrapper_module": t_fwd_module - t_fwd_math,
            "bwd_wrapper_module": t_bwd_module - t_bwd_math,
            "stage_overhead_native": t_stage_native - (t_clone + t_fwd_math + t_bwd_math),
            "stage_overhead_module": t_stage_module - (t_clone + t_fwd_math + t_bwd_math),
        },
        "ratio": {
            "stage_module_over_native": t_stage_module / t_stage_native,
            "fwd_module_over_native": t_fwd_module / t_fwd_native,
            "bwd_module_over_native": t_bwd_module / t_bwd_native,
        },
        "profiler_crosscheck": prof,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=M.SCOPES, default=None,
                    help="profile one scope (default: all three)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write JSON profile to this path")
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    args = ap.parse_args()

    scopes = [args.scope] if args.scope else list(M.SCOPES)
    results = {}
    for scope in scopes:
        r = profile_scope(scope, n=args.samples)
        results[scope] = r
        print(f"\n[{scope}]")
        for k, v in r["medians_s"].items():
            print(f"  {k:>18s} = {v*1e6:9.2f} us")
        print("  residuals (wrapper overhead):")
        for k, v in r["residuals_s"].items():
            print(f"    {k:>24s} = {v*1e6:9.2f} us")
        print("  ratios:")
        for k, v in r["ratio"].items():
            print(f"    {k:>28s} = {v:8.4f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
