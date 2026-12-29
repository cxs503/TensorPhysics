#!/usr/bin/env python3
"""AG-02 workload: SUBOFF shape-parameter AD gradient gate across the solver ladder.

TensorBench case TP-AD-SUBOFF-CT-GEOM-GRAD (spec
``benchmarks/cases/tp_ad_suboff_ct_geom_grad/spec.json``, status pending).
The workload differentiates the bare-hull total drag coefficient through each
solver's *own* step function via the TensorPhysics AD entry, in FP64 and FP32,
and compares against a centred finite difference computed in FP64 at the two
relative step sizes {1e-2, 1e-3}.  A geometry gate (Cb, L/B, volume of the
voxelised hull against the calibrated DARPA SUBOFF mother geometry) runs before
any differentiation; a gate failure invalidates the run.

Three scopes, one fresh process each (``--scope lbm|fem|fvm``):

* ``lbm`` -- delivered: TensorLBM ``suboff_ad`` / ``SuboffAdGeometry``, the
  solver's own step is the GEMM-form differentiable step
  (``tensorlbm.gemm_step.differentiable_step_gemm``); the AD entry builds the
  drag coefficient with the leaf-tensor ``r_over_l`` normalisation so the
  derivative of the *coefficient* (not just the force) is what is compared.
* ``fem`` / ``fvm`` -- not deliverable at the pinned commits: no SUBOFF
  bare-hull drag step function exists in either repository (see
  ``pinned.json``); the scope records the missing key and the gate as failed.

Usage::

    python benchmarks/suboff_ct_geom_grad/workload.py            # all scopes
    python benchmarks/suboff_ct_geom_grad/workload.py --scope lbm

Writes ``metrics.json`` (keys ``<metric>::<scope>``) and per-scope evidence
under ``evidence/``.
"""
from __future__ import annotations

import argparse
import json
import torch
import math
import os
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_EVIDENCE = _HERE / "evidence"

# Sibling solver sources (read-only checkouts) are prepended so the workload
# runs against the *pinned* commits, not whatever is installed in site-packages.
_SIBLINGS = (
    "/root/tensor-ecosystem/TensorLBM/src",
    "/root/tensor-ecosystem/TensorFEM/src",
    "/root/tensor-ecosystem/TensorFVM/src",
)
for _p in _SIBLINGS:
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from tensorlbm.autograd_path import obstacle_force  # noqa: E402

# The seven differentiable SuboffConfig axes (TensorLBM DIFF_PARAM_NAMES).
DIFF_PARAM_NAMES = (
    "r_over_l",
    "sail_scale",
    "fin_scale",
    "l_over_d_mult",
    "nose_len_mult",
    "stern_len_mult",
    "sail_x_mult",
)
FD_STEPS = (1e-2, 1e-3)

# Run point (pinned): the smallest lattice whose *hard* voxelised hull (the
# SDF < 0 solid) passes the 5 % geometry gate; the full sweep fits the
# 30-min per-scope budget (and the 10-min local short-test limit).
L = 60.0
N_STEPS = 4

# Mother geometry (calibrated DARPA SUBOFF, tensorphysics.geometry_fidelity).
MOTHER = {
    "L_m": 4.356,
    "D_m": 0.508,
    "cb": 0.622004411368254,
    "l_over_d": 8.574803149606298,
    "nabla_m3": 0.6992118185852084,
}
GATE_TOL = {"cb_rel": 5e-2, "l_over_d_rel": 1e-2, "nabla_rel": 5e-2}


def _drag_coeff_tensor(run, cfg, geom):
    """TensorPhysics AD entry: drag coefficient with the leaf-tensor normalisation.

    ``Cd = fx / (0.5 rho u^2 pi D L)`` with ``D = 2 r_over_l L`` built from the
    *differentiable* ``r_over_l`` leaf, so ``d(Cd)/d(r_over_l)`` includes the
    diameter normalisation (the spec's drag functional is the coefficient).
    """
    solid = 1.0 - run.weight
    fx = torch.stack([obstacle_force(p, solid)[0] for p in run.probes]).mean()
    r_ol = geom.params.r_over_l
    D = 2.0 * r_ol * float(cfg.L)
    return fx / (0.5 * cfg.rho0 * cfg.u_in**2 * math.pi * D * float(cfg.L))


def _lbm_geometry(cfg, geom):
    """Cb, L/B and volume of the *hard* voxelised hull (the SDF < 0 solid).

    The voxelised hull is the set of cells whose hull SDF is negative (the
    solid the solver's obstacle force integrates over); the soft-sigmoid
    band is deliberately excluded so the volume is not biased by the
    interface width.  The volume is scaled to the mother's physical frame
    (1 cell = L_m / L m).
    """
    from tensorlbm.diff_voxelize import suboff_component_sdfs

    sdf = suboff_component_sdfs(
        grid=cfg.grid, params=geom.params, smooth_k=0.01, device="cpu", dtype=torch.float64
    )["hull"]
    vol_cells = float((sdf < 0).sum())
    L_cells = float(cfg.L)
    D_cells = 2.0 * cfg.r_over_l * L_cells
    cb = vol_cells / (L_cells * D_cells * D_cells)
    l_over_d = L_cells / D_cells
    nabla = vol_cells * (MOTHER["L_m"] / L_cells) ** 3
    return {"cb": cb, "l_over_d": l_over_d, "nabla": nabla}


def _lbm_drag(values, dtype):
    """Forward drag coefficient at ``values`` (a SuboffConfig payload), ``dtype`` forward."""
    import torch
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout

    cfg = SuboffAdConfig(
        L=L, n_steps=N_STEPS, device="cpu", dtype=dtype, solver="gemm",
        checkpoint=False, mults=dict(values),
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64")
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        return float(_drag_coeff_tensor(run, cfg, geom))


def _lbm_ad(dtype):
    """AD gradients of the drag coefficient at the mother values, ``dtype`` track."""
    import torch
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout

    cfg = SuboffAdConfig(
        L=L, n_steps=N_STEPS, device="cpu", dtype=dtype, solver="gemm",
        checkpoint=False, mults={},
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64")
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = _drag_coeff_tensor(run, cfg, geom)
    loss.backward()
    return {
        n: (0.0 if getattr(geom.params, n).grad is None else float(getattr(geom.params, n).grad))
        for n in DIFF_PARAM_NAMES
    }


def _lbm_forward_field(dtype):
    """The forward field (per-probe drag force history) of one rollout, ``dtype``."""
    import torch
    from tensorlbm.autograd_path import obstacle_force
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout

    cfg = SuboffAdConfig(
        L=L, n_steps=N_STEPS, device="cpu", dtype=dtype, solver="gemm",
        checkpoint=False, mults={},
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64")
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        solid = 1.0 - run.weight
        return [float(obstacle_force(p, solid)[0]) for p in run.probes]


def run_lbm_scope() -> dict:
    """Full LBM scope: geometry gate, AD (fp64/fp32), centred FD (fp64), metrics."""
    import torch
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry
    from tensorlbm.suboff_cad import SuboffConfig

    t_start = time.time()
    mother = SuboffConfig()
    base = {n: float(getattr(mother, n)) for n in DIFF_PARAM_NAMES}

    # -- geometry gate (pre-condition) --------------------------------------
    cfg = SuboffAdConfig(
        L=L, n_steps=N_STEPS, device="cpu", dtype="float64", solver="gemm",
        checkpoint=False, mults={},
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64")
    g = _lbm_geometry(cfg, geom)
    gate_dev = {
        "cb_rel": abs(g["cb"] - MOTHER["cb"]) / MOTHER["cb"],
        "l_over_d_rel": abs(g["l_over_d"] - MOTHER["l_over_d"]) / MOTHER["l_over_d"],
        "nabla_rel": abs(g["nabla"] - MOTHER["nabla_m3"]) / MOTHER["nabla_m3"],
    }
    gate_pass = all(v <= GATE_TOL[k] for k, v in gate_dev.items())

    # -- AD gradients (fp64 and fp32) ---------------------------------------
    g_ad64 = _lbm_ad("float64")
    g_ad32 = _lbm_ad("float32")

    # -- centred FD reference (fp64), one parameter at a time, both steps ----
    fd64 = {}
    for p in DIFF_PARAM_NAMES:
        x0 = base[p]
        fd64[p] = {}
        for s in FD_STEPS:
            h = s * x0
            f_plus = _lbm_drag({**base, p: x0 + h}, "float64")
            f_minus = _lbm_drag({**base, p: x0 - h}, "float64")
            fd64[p][s] = (f_plus - f_minus) / (2.0 * h)

    # -- per-parameter relative errors ---------------------------------------
    def _rel(ad, fd):
        return 0.0 if abs(fd) == 0.0 and abs(ad) == 0.0 else (
            float("inf") if abs(fd) == 0.0 else abs(ad - fd) / abs(fd))

    err_fp64 = {p: max(_rel(g_ad64[p], fd64[p][s]) for s in FD_STEPS) for p in DIFF_PARAM_NAMES}
    err_fp32 = {p: max(_rel(g_ad32[p], fd64[p][s]) for s in FD_STEPS) for p in DIFF_PARAM_NAMES}
    diff_32_64 = {p: _rel(g_ad32[p], g_ad64[p]) for p in DIFF_PARAM_NAMES}

    # -- forward field (fp32 vs fp64) ----------------------------------------
    fwd32 = _lbm_forward_field("float32")
    fwdf64 = _lbm_forward_field("float64")
    fwd_rel = max(
        (abs(a - b) / abs(b) if abs(b) > 0 else 0.0) for a, b in zip(fwd32, fwdf64, strict=True)
    )

    metrics = {
        "grad_rel_error_fp64_vs_centred_fd": max(err_fp64.values()),
        "grad_rel_error_fp32_vs_centred_fd_fp64": max(err_fp32.values()),
        "grad_rel_diff_fp32_vs_fp64_same_run": max(diff_32_64.values()),
        "forward_field_rel_diff": fwd_rel,
        "geometry_gate_pass": 1.0 if gate_pass else 0.0,
    }
    return {
        "scope": "lbm",
        "delivered": True,
        "metrics": metrics,
        "per_parameter": {
            "fd64": {p: {str(s): fd64[p][s] for s in FD_STEPS} for p in DIFF_PARAM_NAMES},
            "ad_fp64": g_ad64,
            "ad_fp32": g_ad32,
            "rel_fp64": err_fp64,
            "rel_fp32": err_fp32,
            "diff_32_64": diff_32_64,
        },
        "geometry": {"voxelised": g, "gate_deviations": gate_dev, "gate_pass": gate_pass},
        "forward_field": {"fp32": fwd32, "fp64": fwdf64, "rel_diff": fwd_rel},
        "wall_seconds": round(time.time() - t_start, 1),
    }


def run_missing_scope(scope: str, missing: str) -> dict:
    """FEM/FVM scope: no SUBOFF drag step function at the pinned commit."""
    return {
        "scope": scope,
        "delivered": False,
        "missing": missing,
        "metrics": {
            "grad_rel_error_fp64_vs_centred_fd": None,
            "grad_rel_error_fp32_vs_centred_fd_fp64": None,
            "grad_rel_diff_fp32_vs_fp64_same_run": None,
            "forward_field_rel_diff": None,
            "geometry_gate_pass": 0.0,
        },
        "wall_seconds": 0.0,
    }


MISSING = {
    "fem": (
        "no SUBOFF bare-hull drag step function in the pinned TensorFEM: the repository has "
        "structural/ice step functions (nonlinear_step, shell_nonlinear_step, suboff_ice_collision) "
        "and a revolved-mesh builder (suboff_geometry), but no differentiable drag functional "
        "for the bare hull"
    ),
    "fvm": (
        "no SUBOFF bare-hull drag step function in the pinned TensorFVM: the repository has "
        "a general 2-D MAC SIMPLE solver (solver.SimpleSolver) and a Fourier-body discrete "
        "adjoint (adjoint_shape), but no SUBOFF bare-hull drag functional and no torch-autograd "
        "step for it"
    ),
}


def _run_scope(scope: str) -> dict:
    if scope == "lbm":
        return run_lbm_scope()
    if scope in MISSING:
        return run_missing_scope(scope, MISSING[scope])
    raise ValueError(f"unknown scope {scope!r}")




# --------------------------------------------------------------------------- #
# Chunked execution (--part): each piece is a short (< 120 s) fresh process
# --------------------------------------------------------------------------- #
# The full LBM scope (~8 min at L=60) is split into parts so the evidence can be
# produced on a runner with a short per-command budget.  Each part writes its
# own JSON under evidence/; `--part assemble` merges them into the scope result
# and the metrics file.  The parts are independent fresh processes (the spec's
# isolation requirement is preserved per part).

def _part_ad() -> dict:
    """Geometry gate + AD gradients (fp64 and fp32)."""
    import torch
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry
    from tensorlbm.suboff_cad import SuboffConfig

    mother = SuboffConfig()
    base = {n: float(getattr(mother, n)) for n in DIFF_PARAM_NAMES}
    cfg = SuboffAdConfig(
        L=L, n_steps=N_STEPS, device="cpu", dtype="float64", solver="gemm",
        checkpoint=False, mults={},
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64")
    g = _lbm_geometry(cfg, geom)
    gate_dev = {
        "cb_rel": abs(g["cb"] - MOTHER["cb"]) / MOTHER["cb"],
        "l_over_d_rel": abs(g["l_over_d"] - MOTHER["l_over_d"]) / MOTHER["l_over_d"],
        "nabla_rel": abs(g["nabla"] - MOTHER["nabla_m3"]) / MOTHER["nabla_m3"],
    }
    gate_pass = all(v <= GATE_TOL[k] for k, v in gate_dev.items())
    g_ad64 = _lbm_ad("float64")
    g_ad32 = _lbm_ad("float32")
    return {"base": base, "geometry": g, "gate_deviations": gate_dev, "gate_pass": gate_pass,
            "ad_fp64": g_ad64, "ad_fp32": g_ad32}


def _part_fd(param: str) -> dict:
    """Centred-FD reference for one parameter, both steps (FP64)."""
    from tensorlbm.suboff_cad import SuboffConfig

    mother = SuboffConfig()
    base = {n: float(getattr(mother, n)) for n in DIFF_PARAM_NAMES}
    x0 = base[param]
    fd = {}
    for s in FD_STEPS:
        h = s * x0
        f_plus = _lbm_drag({**base, param: x0 + h}, "float64")
        f_minus = _lbm_drag({**base, param: x0 - h}, "float64")
        fd[str(s)] = (f_plus - f_minus) / (2.0 * h)
    return {"param": param, "fd": fd}


def _part_fwd() -> dict:
    """Forward field (per-probe drag force history), fp32 and fp64."""
    fwd32 = _lbm_forward_field("float32")
    fwdf64 = _lbm_forward_field("float64")
    rel = max(
        (abs(a - b) / abs(b) if abs(b) > 0 else 0.0) for a, b in zip(fwd32, fwdf64, strict=True)
    )
    return {"fp32": fwd32, "fp64": fwdf64, "rel_diff": rel}


def _part_assemble() -> dict:
    """Merge the part JSONs into the LBM scope result and the metrics file."""
    import json as _json

    ad = _json.loads((_EVIDENCE / "lbm_ad.json").read_text())
    fwd = _json.loads((_EVIDENCE / "lbm_fwd.json").read_text())
    fd64 = {}
    for p in DIFF_PARAM_NAMES:
        part = _json.loads((_EVIDENCE / f"lbm_fd_{p}.json").read_text())
        fd64[p] = {float(s): v for s, v in part["fd"].items()}

    def _rel(ad_, fd_):
        return 0.0 if abs(fd_) == 0.0 and abs(ad_) == 0.0 else (
            float("inf") if abs(fd_) == 0.0 else abs(ad_ - fd_) / abs(fd_))

    err_fp64 = {p: max(_rel(ad["ad_fp64"][p], fd64[p][s]) for s in FD_STEPS) for p in DIFF_PARAM_NAMES}
    err_fp32 = {p: max(_rel(ad["ad_fp32"][p], fd64[p][s]) for s in FD_STEPS) for p in DIFF_PARAM_NAMES}
    diff_32_64 = {p: _rel(ad["ad_fp32"][p], ad["ad_fp64"][p]) for p in DIFF_PARAM_NAMES}

    metrics = {
        "grad_rel_error_fp64_vs_centred_fd": max(err_fp64.values()),
        "grad_rel_error_fp32_vs_centred_fd_fp64": max(err_fp32.values()),
        "grad_rel_diff_fp32_vs_fp64_same_run": max(diff_32_64.values()),
        "forward_field_rel_diff": fwd["rel_diff"],
        "geometry_gate_pass": 1.0 if ad["gate_pass"] else 0.0,
    }
    return {
        "scope": "lbm",
        "delivered": True,
        "metrics": metrics,
        "per_parameter": {
            "fd64": {p: {str(s): fd64[p][s] for s in FD_STEPS} for p in DIFF_PARAM_NAMES},
            "ad_fp64": ad["ad_fp64"],
            "ad_fp32": ad["ad_fp32"],
            "rel_fp64": err_fp64,
            "rel_fp32": err_fp32,
            "diff_32_64": diff_32_64,
        },
        "geometry": {"voxelised": ad["geometry"], "gate_deviations": ad["gate_deviations"],
                     "gate_pass": ad["gate_pass"]},
        "forward_field": {"fp32": fwd["fp32"], "fp64": fwd["fp64"], "rel_diff": fwd["rel_diff"]},
    }


def _run_part(part: str, param: str | None) -> dict:
    _EVIDENCE.mkdir(parents=True, exist_ok=True)
    if part == "ad":
        res = _part_ad()
        (_EVIDENCE / "lbm_ad.json").write_text(json.dumps(res, indent=2) + "\n")
        return {"part": part, "ok": True}
    if part == "fd":
        res = _part_fd(param)
        (_EVIDENCE / f"lbm_fd_{param}.json").write_text(json.dumps(res, indent=2) + "\n")
        return {"part": part, "param": param, "ok": True}
    if part == "fwd":
        res = _part_fwd()
        (_EVIDENCE / "lbm_fwd.json").write_text(json.dumps(res, indent=2) + "\n")
        return {"part": part, "ok": True}
    if part == "assemble":
        res = _part_assemble()
        (_EVIDENCE / "lbm.json").write_text(json.dumps(res, indent=2) + "\n")
        return {"part": part, "ok": True, "result": res}
    raise ValueError(f"unknown part {part!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=("lbm", "fem", "fvm", "all"), default="all")
    ap.add_argument("--part", choices=("ad", "fd", "fwd", "assemble", None), default=None)
    ap.add_argument("--param", default=None)
    ap.add_argument("--out", default=str(_HERE / "metrics.json"))
    args = ap.parse_args(argv)

    if args.part is not None:
        res = _run_part(args.part, args.param)
        print(json.dumps({"part": args.part, "ok": res["ok"]}))
        return 0
    scopes = ("lbm", "fem", "fvm") if args.scope == "all" else (args.scope,)
    _EVIDENCE.mkdir(parents=True, exist_ok=True)

    results = {}
    for scope in scopes:
        # one fresh process per scope (the spec's isolation requirement)
        proc = subprocess.run(
            [sys.executable, str(__file__), "--scope", scope, "--out", "/dev/null"],
            capture_output=True, text=True, timeout=1800,
        )
        if proc.returncode != 0:
            results[scope] = {
                "scope": scope, "delivered": False,
                "error": f"scope process failed (rc={proc.returncode}): {proc.stderr[-400:]}",
                "metrics": {m: None for m in (
                    "grad_rel_error_fp64_vs_centred_fd",
                    "grad_rel_error_fp32_vs_centred_fd_fp64",
                    "grad_rel_diff_fp32_vs_fp64_same_run",
                    "forward_field_rel_diff",
                    "geometry_gate_pass",
                )},
            }
        else:
            # the subprocess wrote its evidence to stdout as JSON
            results[scope] = json.loads(proc.stdout.strip().splitlines()[-1])

    # -- metrics.json --------------------------------------------------------
    metrics = {}
    for scope, res in results.items():
        for m, v in res["metrics"].items():
            metrics[f"{m}::{scope}"] = v
    (Path(args.out)).write_text(json.dumps(metrics, indent=2) + "\n")

    # -- per-scope evidence ---------------------------------------------------
    for scope, res in results.items():
        (_EVIDENCE / f"{scope}.json").parent.mkdir(parents=True, exist_ok=True)
        (_EVIDENCE / f"{scope}.json").write_text(json.dumps(res, indent=2) + "\n")

    print(json.dumps({"scopes": {s: r["delivered"] for s, r in results.items()}, "metrics": metrics}))
    return 0


if __name__ == "__main__":
    # when run as a subprocess with --scope, emit the scope result as the last
    # stdout line (JSON) and exit; the parent collects it
    if "--scope" in sys.argv and "--out" in sys.argv:
        _argv = sys.argv[1:]
        scope = _argv[_argv.index("--scope") + 1]
        res = _run_scope(scope)
        print(json.dumps(res))
        sys.exit(0)
    sys.exit(main())
