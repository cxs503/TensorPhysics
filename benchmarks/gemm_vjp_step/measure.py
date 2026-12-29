#!/usr/bin/env python3
"""W1-AG-01 step-level measurement: shared GEMM/VJP module vs solver-native paths.

Implements the workload of TensorBench case TP-GEMM-D3Q19-STEP-AD (spec.json):
for each of the three pinned solver configurations (scopes ``tensorlbm`` /
``tensordg`` / ``tensorfvm``) ONE FRESH PROCESS measures, on the same FP64 CPU
input, the three metrics of the case specification:

* ``forward_rel_diff_fp64`` -- max over compared entries of
  ``|module - native| / |native|``;
* ``grad_rel_l2_vs_centred_fd`` -- ``||g_vjp - g_fd||_2 / ||g_fd||_2`` where
  ``g_vjp`` is the shared-module VJP with cotangent ``g`` and ``g_fd`` is the
  centred directional finite difference of the NATIVE product (gradient of
  ``x -> <native(x), g>`` with step ``h = 1e-5``);
* ``step_wallclock_ratio_module_vs_native`` -- median of nine timed samples per
  stage (stage = one forward plus one VJP), one warm-up per path excluded,
  module and native samples interleaved.

The orchestrator (no ``--scope``) spawns one fresh process per scope and merges
the three per-scope results into ``evidence/metrics.json`` with the flat
scope-qualified keys ``<metric>::<scope>`` required by the spec.

Native paths are the solver-native products at the pinned sibling commits
(case ``pinned.json``; the FVM re-pin is recorded in ``evidence/repin_note.md``).
They are extracted READ-ONLY via ``git archive`` into a private temporary
directory; no sibling working tree is modified.  All computation is CPU, FP64.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
WORKTREE_SRC = HERE.parents[1] / "src"

SEED = 20261229
H_FD = 1e-5
N_SAMPLES = 9
N_WARMUP = 1
TAU = 0.75  # BGK relaxation time for the TensorLBM pinned configuration

# Pinned sibling commits (case pinned.json; FVM re-pin recorded in
# evidence/repin_note.md).  The ecosystem root is taken from the environment
# (TENSOR_ECOSYSTEM_ROOT) so this script carries no site-specific paths.
PINS = {
    "tensorlbm": ("TensorLBM", "fb02d68305eb8d877ec5bfafa2ad9ce580327c9d", "src/tensorlbm"),
    "tensordg": ("TensorDG", "523d3d55c0a61da73c102ae067900a3392fac30b", "tensordg"),
    "tensorfvm": ("TensorFVM", "ca7a91d8ae96634f5a2651de8b31d954044c28ee", "src/tensorfvm"),
}
SCOPES = ("tensorlbm", "tensordg", "tensorfvm")


def _ecosystem_root() -> Path:
    return Path(os.environ.get("TENSOR_ECOSYSTEM_ROOT", str(Path.home() / "tensor-ecosystem")))


def _extract_native(scope: str) -> Path:
    """Read-only extraction of the pinned native package into a private temp dir."""
    repo, sha, tree_path = PINS[scope]
    dest = Path(tempfile.mkdtemp(prefix="ro_"))
    src = _ecosystem_root() / repo
    cmd = ["git", "-C", str(src), "archive", sha, tree_path]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git archive failed for {repo}@{sha[:8]}: {proc.stderr[:200]!r}")
    import tarfile
    import io
    buf = io.BytesIO(proc.stdout)
    with tarfile.open(fileobj=buf, mode="r|") as tf:
        tf.extractall(dest)
    (dest / ".pin").write_text(f"{repo} {sha} {tree_path}\n")
    return dest


# --------------------------------------------------------------------------- #
# per-scope workloads: (module_fn, native_fn, differentiable input, cotangent)
# --------------------------------------------------------------------------- #
def _build_tensorlbm():
    import numpy as np
    from tensorlbm.gemm_step import build_mats, collide_gemm
    from tensorphysics.gemm_vjp import collision_split

    gen = torch.Generator().manual_seed(SEED)
    p_np, m_np = build_mats(TAU, dtype=np.float64)
    P = torch.as_tensor(p_np, dtype=torch.float64)
    M = torch.as_tensor(m_np, dtype=torch.float64)
    f = 1.0 + 0.05 * torch.randn(19, 6, 6, 6, generator=gen, dtype=torch.float64)
    g = torch.randn(19, 6, 6, 6, generator=gen, dtype=torch.float64)

    def module_fn(x):
        return collision_split(x, P, M)

    def native_fn(x):
        return collide_gemm(x, P, M, split=True)

    return module_fn, native_fn, f, g, {"f": list(f.shape), "P": list(P.shape), "M": list(M.shape), "tau": TAU}


def _build_tensordg():
    from tensordg.gemm import apply_axis
    from tensorphysics.gemm_vjp import axis_contraction

    gen = torch.Generator().manual_seed(SEED)
    values = torch.randn(24, 24, 16, generator=gen, dtype=torch.float64)
    operator = torch.randn(20, 16, generator=gen, dtype=torch.float64)
    g = torch.randn(24, 24, 20, generator=gen, dtype=torch.float64)

    def module_fn(x):
        return axis_contraction(x, operator)

    def native_fn(x):
        return apply_axis(x, operator, -1, backend="custom_ad")

    return module_fn, native_fn, values, g, {"values": list(values.shape), "operator": list(operator.shape)}


def _build_tensorfvm():
    from tensorfvm.local_linalg import apply_local_matrix
    from tensorphysics.gemm_vjp import local_matrix_product

    gen = torch.Generator().manual_seed(SEED)
    matrix = torch.randn(128, 6, 4, generator=gen, dtype=torch.float64)
    rhs = torch.randn(128, 4, 3, generator=gen, dtype=torch.float64)
    g = torch.randn(128, 6, 3, generator=gen, dtype=torch.float64)

    def module_fn(x):
        return local_matrix_product(matrix, x)

    def native_fn(x):
        return apply_local_matrix(matrix, x)

    return module_fn, native_fn, rhs, g, {"matrix": list(matrix.shape), "rhs": list(rhs.shape)}


BUILDERS = {"tensorlbm": _build_tensorlbm, "tensordg": _build_tensordg, "tensorfvm": _build_tensorfvm}


# --------------------------------------------------------------------------- #
# metric primitives
# --------------------------------------------------------------------------- #
def forward_rel_diff(module_fn, native_fn, x):
    m = module_fn(x)
    n = native_fn(x)
    rel = (m - n).abs() / n.abs()
    return float(rel.max()), float((m - n).abs().max())


def centred_fd_grad(native_fn, x, g, h):
    """Centred directional FD of the native product: grad of x -> <native(x), g>."""
    fd = torch.empty_like(x)
    xf, gf, df = x.reshape(-1), g.reshape(-1), fd.reshape(-1)
    for i in range(x.numel()):
        xp = x.clone()
        xm = x.clone()
        xf = xp.reshape(-1)
        xf[i] += h
        xm.reshape(-1)[i] -= h
        df[i] = (torch.dot(native_fn(xp).reshape(-1), gf) - torch.dot(native_fn(xm).reshape(-1), gf)) / (2.0 * h)
    return fd


def grad_rel_l2(module_fn, native_fn, x, g, h):
    leaf = x.clone().requires_grad_(True)
    (g_vjp,) = torch.autograd.grad(module_fn(leaf), leaf, g)
    g_fd = centred_fd_grad(native_fn, x, g, h)
    return float((g_vjp - g_fd).norm() / g_fd.norm())


def _stage(fn, x, g):
    leaf = x.clone().requires_grad_(True)
    y = fn(leaf)
    return torch.autograd.grad(y, leaf, g)[0]


def wallclock_ratio(module_fn, native_fn, x, g, n_samples=N_SAMPLES, n_warmup=N_WARMUP):
    for _ in range(n_warmup):
        _stage(module_fn, x, g)
        _stage(native_fn, x, g)
    t_mod, t_nat = [], []
    for _ in range(n_samples):
        t0 = time.perf_counter()
        _stage(module_fn, x, g)
        t_mod.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        _stage(native_fn, x, g)
        t_nat.append(time.perf_counter() - t0)
    med_m, med_n = statistics.median(t_mod), statistics.median(t_nat)
    return med_m / med_n, t_mod, t_nat


# --------------------------------------------------------------------------- #
# worker / orchestrator
# --------------------------------------------------------------------------- #
def worker(scope: str, out: Path) -> None:
    native_root = _extract_native(scope)
    # package roots: LBM/FVM archives contain src/<pkg>, DG contains <pkg> at top
    for cand in (native_root / "src", native_root):
        if (cand / PINS[scope][2].split("/")[-1]).is_dir():
            sys.path.insert(0, str(cand))
            break
    sys.path.insert(0, str(WORKTREE_SRC))

    module_fn, native_fn, x, g, shapes = BUILDERS[scope]()
    fwd_rel, fwd_abs = forward_rel_diff(module_fn, native_fn, x)
    grad_rel = grad_rel_l2(module_fn, native_fn, x, g, H_FD)
    ratio, t_mod, t_nat = wallclock_ratio(module_fn, native_fn, x, g)

    repo, sha, tree_path = PINS[scope]
    result = {
        "scope": scope,
        "seed": SEED,
        "pin": {"repo": repo, "commit": sha, "tree_path": tree_path},
        "shapes": shapes,
        "metrics": {
            "forward_rel_diff_fp64": fwd_rel,
            "grad_rel_l2_vs_centred_fd": grad_rel,
            "step_wallclock_ratio_module_vs_native": ratio,
        },
        "forward_max_abs_diff": fwd_abs,
        "fd": {"h": H_FD, "n_native_evals": 2 * x.numel()},
        "wallclock_samples_s": {"module": t_mod, "native": t_nat},
        "wallclock_medians_s": {
            "module": statistics.median(t_mod),
            "native": statistics.median(t_nat),
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[{scope}] " + " ".join(f"{k}={v:.3e}" for k, v in result["metrics"].items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=SCOPES, help="run one scope in this (fresh) process")
    ap.add_argument("--out", type=Path, help="per-scope output JSON (worker mode)")
    ap.add_argument("--evidence-dir", type=Path, default=EVIDENCE,
                    help="output directory for merged evidence (default: <repo>/benchmarks/gemm_vjp_step/evidence)")
    args = ap.parse_args()

    if args.scope:
        worker(args.scope, args.out or EVIDENCE / f"{args.scope}.json")
        return

    ev_dir = args.evidence_dir
    ev_dir.mkdir(parents=True, exist_ok=True)
    per_scope = {}
    for scope in SCOPES:
        out = ev_dir / f"{scope}.json"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               "--scope", scope, "--out", str(out)])
        if proc.returncode != 0:
            raise SystemExit(f"worker for {scope} failed")
        per_scope[scope] = json.loads(out.read_text())

    metrics = {}
    for scope in SCOPES:
        for name, value in per_scope[scope]["metrics"].items():
            metrics[f"{name}::{scope}"] = value
    (ev_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    manifest = {
        "case_id": "TP-GEMM-D3Q19-STEP-AD",
        "agenda_item": "AG-01 (TensorPhysics HPC agenda wave-1)",
        "seed": SEED,
        "fd_step": H_FD,
        "timing": {"samples_per_stage": N_SAMPLES, "warmup_per_path": N_WARMUP,
                   "aggregation": "median", "interleaved": True},
        "pinned_commits": {s: {"repo": PINS[s][0], "commit": PINS[s][1]} for s in SCOPES},
        "repin": "TensorFVM re-pinned ddb2b022 -> ca7a91d8, see evidence/repin_note.md",
        "per_scope": {s: per_scope[s]["pin"] for s in SCOPES},
        "shapes": {s: per_scope[s]["shapes"] for s in SCOPES},
        "wallclock_medians_s": {s: per_scope[s]["wallclock_medians_s"] for s in SCOPES},
        "wallclock_samples_s": {s: per_scope[s]["wallclock_samples_s"] for s in SCOPES},
        "forward_max_abs_diff": {s: per_scope[s]["forward_max_abs_diff"] for s in SCOPES},
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (ev_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
