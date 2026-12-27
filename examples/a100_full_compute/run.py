"""A100 physical-workload experiment; CPU mode is correctness evidence only."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from statistics import median

import numpy as np
import torch
from acceptance import check as check_gpu_acceptance
from acceptance import resolve as resolve_acceptance
from energy import board_energy
from torch import nn

PIN = "a6d81d659c7a888e874fbc85dd89aaf96cc04062"
HASHES = {
    "batched_pcg": "bd94e8bf8edf87978c0d9e8ac36b09c09c71d9ad1ed9ad323983e8d63a9553e4",
    "solid3d": "d638564b5ef76f269e1578073a38ce5f706d911ff7e5e0b330b06064e7645e88",
    "sparse_core": "3e4f8509bac6569e2c1d5c788a42ca320b6e4ea0eb874644fc25e5b06ca9e7f8",
}


def load_fem(root):
    modules = []
    for name, digest in HASHES.items():
        path = root / "src/tensorfem" / (name + ".py")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("TensorFEM pin mismatch: " + str(path))
        spec = importlib.util.spec_from_file_location("_a100_" + name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


class Elasticity:
    """Unit cube, two isotropic phases (layer interface y=0.5), clamped x=0.
    E and traction nondimensionalized by reference modulus and length.
    HEX8 integration and sparse assembly/CG are upstream TensorFEM kernels.
    """

    def __init__(self, root, n, device):
        self.batched, self.fem, self.sparse = load_fem(root)
        self.device = device
        self.n = n
        if n < 2 or n % 2:
            raise ValueError("even mesh n>=2 required")
        nodes, cells = self.fem.structured_hex_mesh(1.0, 1.0, 1.0, n, n, n)
        self.nodes, self.cells = nodes.to(device), cells.to(device)
        self.nd = 3 * len(nodes)
        self.fixed = (self.nodes[:, 0] == 0).repeat_interleave(3)
        self.free = ~self.fixed
        self.phase = self.nodes[self.cells][:, :, 1].mean(1) >= 0.5
        self.ed = (3 * self.cells[..., None] + torch.arange(3, device=device)).reshape(
            -1, 24
        )
        # Every cell is a translated regular cube: one integrated stiffness suffices.
        one = self.nodes.new_ones(1)
        d = self.fem.elasticity_matrix_3d(one, 0.3 * one)
        ke, _ = self.fem.hex8_stiffness(self.nodes[self.cells[:1]], d)
        self.ks, self.ds = [], []
        for mask in (~self.phase, self.phase):
            ed = self.ed[mask]
            k = self.sparse.assemble_coo(
                ke.expand(len(ed), -1, -1), ed, self.nd
            ).coalesce()
            ix = k.indices()
            keep = self.free[ix[0]] & self.free[ix[1]]
            diag = (ix[0] == ix[1]) & keep
            self.ds.append(
                one.new_zeros(self.nd).scatter_add_(0, ix[0, diag], k.values()[diag])
            )
            self.ks.append(
                torch.sparse_coo_tensor(
                    ix[:, keep], k.values()[keep], k.shape, device=device
                )
                .coalesce()
                .to_sparse_csr()
            )
        # Consistent nodal weights for uniform face traction (tensor-product
        # trapezoidal rule integrates bilinear face shape functions exactly).
        self.weights = (
            (self.nodes[:, 0] == 1).double()
            * torch.where((self.nodes[:, 1] == 0) | (self.nodes[:, 1] == 1), 0.5, 1.0)
            * torch.where((self.nodes[:, 2] == 0) | (self.nodes[:, 2] == 1), 0.5, 1.0)
            / n**2
        )

    def rhs(self, p):
        return (self.weights[:, None] * p[2:]).reshape(-1)

    def operator(self, p):
        def mv(v):
            return (
                p[0] * self.sparse.sparse_mv(self.ks[0], v)
                + p[1] * self.sparse.sparse_mv(self.ks[1], v)
                + v * self.fixed
            )

        return mv

    def solve(self, p, guess=None):
        b = self.rhs(p)
        mv = self.operator(p)
        diag = p[0] * self.ds[0] + p[1] * self.ds[1] + self.fixed
        if guess is not None:
            guess = guess.double().masked_fill(self.fixed, 0.0)
        r = self.sparse.conjugate_gradient(
            mv, b, diagonal=diag, x0=guess, rtol=1e-9, maxiter=3000
        )
        u = r.x
        rel = float((mv(u) - b).norm() / b.norm())
        if (
            not r.converged
            or not math.isfinite(rel)
            or rel > 1e-8
            or float(u[self.fixed].abs().max()) != 0
        ):
            raise RuntimeError(f"FEM gate failed: {rel}")
        return u, r.iterations, rel

    def prepare_packed(self):
        """Build one rectangular CSR once, retaining the original pair for checks."""
        if hasattr(self, "packed_csr"):
            return
        n = self.n
        # TensorFEM's structured HEX8 node order is z, y, x then component.
        # The two phases share only the free rows in the y=1/2 plane.
        dof = torch.arange(self.nd, device=self.device)
        interface = dof.view(n + 1, n + 1, n + 1, 3)[:, n // 2, 1:].flatten()
        phase1_rows = dof.clone()
        phase1_rows[interface] = self.nd + torch.arange(
            len(interface), device=self.device
        )
        k0, k1 = (k.to_sparse_coo().coalesce() for k in self.ks)
        row, col = k1.indices()
        fixed = dof[self.fixed]
        indices = torch.cat(
            (k0.indices(), torch.stack((phase1_rows[row], col)), fixed.expand(2, -1)),
            dim=1,
        )
        values = torch.cat((k0.values(), k1.values(), k0.values().new_ones(len(fixed))))
        packed = (
            torch.sparse_coo_tensor(
                indices, values, (self.nd + len(interface), self.nd), device=self.device
            )
            .coalesce()
            .to_sparse_csr()
        )
        if packed._nnz() != len(values):
            raise RuntimeError("unexpected overlap between packed stiffness rows")
        # Use short indices where representable, with FP64 values throughout.
        if max(packed.size(0), packed._nnz()) <= torch.iinfo(torch.int32).max:
            packed = torch.sparse_csr_tensor(
                packed.crow_indices().int(),
                packed.col_indices().int(),
                packed.values(),
                size=packed.shape,
                device=self.device,
            )
        upper = (self.nodes[:, 1] > 0.5).repeat_interleave(3)
        self.packed_upper = torch.cat((upper, upper.new_ones(len(interface))))
        self.packed_csr = packed

    def packed_operator(self, params):
        """One SpMM per PCG operator application for all loads and both phases."""
        self.prepare_packed()
        n = self.n
        # The main part has phase 0 on the interface, phase 1 above it,
        # and identity on every constrained row. The tail is all phase 1.
        e0, e1 = params[:, 0], params[:, 1]
        scale = torch.where(self.packed_upper[:, None], e1, e0)
        scale[: self.nd].masked_fill_(self.fixed[:, None], 1)

        def mv(x):
            product = torch.sparse.mm(self.packed_csr, x).mul_(scale)
            out, tail = product[: self.nd], product[self.nd :]
            # Disjoint destinations, no atomic scatter or per-iteration indexing.
            plane = out.view(n + 1, n + 1, n + 1, 3, -1)[:, n // 2, 1:]
            plane.add_(tail.view_as(plane))
            return out

        return mv

    def solve_batch(self, params, guess=None, check_every=8, *, packed=False):
        """One independent SPD system per column, with shared phase operators."""
        ncase = len(params)
        b = (
            (self.weights[:, None, None] * params[:, 2:].T[None, :, :])
            .reshape(self.nd, ncase)
            .contiguous()
        )
        fixed = self.fixed[:, None]
        e0, e1 = params[:, 0], params[:, 1]
        diag = self.ds[0][:, None] * e0 + self.ds[1][:, None] * e1 + fixed

        def mv(x):
            return (
                torch.sparse.mm(self.ks[0], x) * e0
                + torch.sparse.mm(self.ks[1], x) * e1
                + x * fixed
            )

        x0 = (
            None
            if guess is None
            else guess.double().T.contiguous().masked_fill(fixed, 0.0)
        )
        apply = self.packed_operator(params) if packed else mv
        r = self.batched.batched_pcg(
            apply, b, diag, x0=x0, rtol=1e-9, maxiter=3000, check_every=check_every
        )
        # Always verify with the original two phase operators. Zero loads
        # require an exactly zero solution, as in TensorFEM's PCG contract.
        zero = (b == 0).all(dim=0)
        rel = (mv(r.x) - b).norm(dim=0) / b.norm(dim=0).masked_fill(zero, 1.0)
        ok = (
            torch.isfinite(rel).all()
            & (rel <= 1e-8).all()
            & ((r.x * fixed) == 0).all()
            & (~zero | (r.x == 0).all(dim=0)).all()
        )
        if not bool(ok):
            raise RuntimeError("FEM gate failed in a batched column")
        return r.x.T.contiguous(), r.iterations.tolist(), rel.tolist()

    def oracle(self, p):
        model = self.fem.SolidModel(
            self.nodes,
            self.cells,
            torch.where(self.phase, p[1], p[0]),
            self.nodes.new_tensor(0.3),
            self.rhs(p),
            torch.where(self.fixed)[0],
        )
        return self.fem.solve_solid(model)


class Operator(nn.Module):
    """Coordinate-conditioned low-rank neural operator; output all displacement components."""

    def __init__(self, width):
        super().__init__()
        self.rank = width
        self.branch = nn.Sequential(
            nn.Linear(5, width), nn.GELU(), nn.Linear(width, width * 3)
        )
        self.trunk = nn.Sequential(
            nn.Linear(3, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, p, xyz):
        b = self.branch(torch.cat((p[:, :2] / 5.0, p[:, 2:] * 100.0), dim=1)).reshape(
            -1, self.rank, 3
        )
        t = self.trunk(xyz)
        return torch.einsum("nr,brc->bnc", t, b) * xyz[None, :, 0, None]


def make_model(args, device):
    if getattr(args, "model", "coordinate") == "physics":
        from learned import PhysicsOperator

        return PhysicsOperator(args.width).to(device)
    return Operator(args.width).to(device)


def predict(model, p, xyz):
    if hasattr(model, "observe"):
        return model(p, xyz.float())
    return model(p.float(), xyz.float())


def cases(count, seed, device):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((count, 5), generator=g, dtype=torch.float64)
    x[:, :2] = 1 + 4 * x[:, :2]
    x[:, 2:] = (0.5 + x[:, 2:]) * 0.01
    return x.to(device)


def train(model, opt, p, u, xyz, steps, amp):
    # All labels are accepted FEM solutions. Loss/optimizer state remain FP32.
    scale = 0.01
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pred = predict(model, p, xyz)
        loss = (pred.float() - u.reshape_as(pred).float() / scale).square().mean()
        loss.backward()
        opt.step()
    if hasattr(model, "observe"):
        model.observe(p, u)
    return loss.detach()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(args, mode, *, state=None, collect=None):
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("only CPU and A100 CUDA runs are supported")
    acceptance = resolve_acceptance(getattr(args, "acceptance", None))
    gpu_total = None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing CPU substitution")
        name = torch.cuda.get_device_name(device)
        gpu_total = torch.cuda.get_device_properties(device).total_memory
        check_gpu_acceptance(acceptance, name, gpu_total, torch.cuda.device_count())
    if mode not in ("01", "02", "03", "04", "05", "06", "07"):
        raise ValueError("invalid run mode")
    batch = getattr(args, "fem_batch", None) or args.group
    if not 1 <= batch <= args.group:
        raise ValueError("FEM batch must be between 1 and the training group size")
    layout = getattr(args, "fem_layout", "auto")
    if layout not in ("auto", "split", "packed"):
        raise ValueError("unknown stiffness layout")
    # Calibration resolves auto. Untuned direct runs retain the original operator.
    if layout == "auto" or batch == 1:
        layout = "split"
    check_every = getattr(args, "check_every", 8)
    if state is None:
        state = {}
    fresh = not state
    if fresh:
        mesh = Elasticity(args.fem, args.n, device)
        torch.manual_seed(args.seed)
        model = make_model(args, device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    else:
        mesh, model, opt = state["mesh"], state["model"], state["opt"]
    ps = cases(args.cases, args.seed, device)
    groups = list(ps.split(args.group))
    if len(groups) < 2:
        raise ValueError("at least two groups required")
    amp = device.type == "cuda"
    streams = (
        [torch.cuda.Stream(device=device) for _ in range(2)] if amp else [None, None]
    )

    def scope(i):
        return torch.cuda.stream(streams[i]) if amp else nullcontext()

    def nvtx(label):
        return torch.cuda.nvtx.range(label) if amp else nullcontext()

    @torch.no_grad()
    def solve_group(group, warm=False):
        with scope(0), nvtx("FP64_FEM"):
            guess = None
            if warm:
                guess = 0.01 * predict(model, group, mesh.nodes).reshape(len(group), -1)
            fields = []
            iters = []
            residuals = []
            for j in range(0, len(group), batch):
                part = group[j : j + batch]
                initial = None if guess is None else guess[j : j + batch]
                if batch == 1:
                    u, it, rel = mesh.solve(
                        part[0], None if initial is None else initial[0]
                    )
                    fields.append(u[None, :])
                    iters.append(it)
                    residuals.append(rel)
                else:
                    u, it, rel = mesh.solve_batch(
                        part, initial, check_every, packed=layout == "packed"
                    )
                    fields.append(u)
                    iters.extend(it)
                    residuals.extend(rel)
            values = fields[0] if len(fields) == 1 else torch.cat(fields)
            if amp:
                streams[0].synchronize()
            return values, iters, residuals

    def train_group(p, u):
        with scope(1), nvtx("BF16_TRAIN"):
            loss = train(model, opt, p, u, mesh.nodes, args.steps, amp)
            if amp:
                streams[1].synchronize()
            return float(loss)

    synchronize(device)
    pre = [solve_group(p) for p in groups] if mode == "02" else None
    if fresh:
        # Exercise the full working shapes once. Producer on default CUDA stream
        # must finish before first consumption on the dedicated solver stream.
        warm_p = cases(args.group, args.seed + 50000, device)
        synchronize(device)
        warm_u = solve_group(warm_p)[0]
        if mode != "01":
            train_group(warm_p, warm_u)
        del warm_u
        torch.manual_seed(args.seed)
        model = make_model(args, device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        state.update(mesh=mesh, model=model, opt=opt, updates=0)
    synchronize(device)
    if amp:
        torch.cuda.reset_peak_memory_stats(device)
    results = []
    losses = []
    parallel = mode in ("04", "05", "07")
    with board_energy(device) as energy, nvtx("A100_MEASURE"):
        start_ns = time.time_ns()
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i, p in enumerate(groups):
                if parallel and i > 0:
                    tr = pool.submit(train_group, groups[i - 1], results[-1][0])
                    sf = pool.submit(solve_group, p)
                    results.append(sf.result())
                    losses.append(tr.result())
                else:
                    if mode in ("03", "06") and i > 0:
                        losses.append(train_group(groups[i - 1], results[-1][0]))
                    results.append(
                        pre[i]
                        if pre is not None
                        else solve_group(p, mode == "06" and i > 0)
                    )
            if mode != "01":
                if mode == "02":
                    losses = [train_group(p, r[0]) for p, r in zip(groups, results)]
                else:
                    losses.append(train_group(groups[-1], results[-1][0]))
        synchronize(device)
        elapsed = time.perf_counter() - start
        stop_ns = time.time_ns()
    peak = torch.cuda.max_memory_allocated(device) if amp else None
    if peak is not None:
        budget = (
            72 * 1024**3
            if acceptance == "strict-80g"
            else int(0.9 * gpu_total)
        )
        if peak > budget:
            raise RuntimeError("peak allocation exceeds the acceptance memory budget")
    state["updates"] += len(losses) * args.steps
    if not all(math.isfinite(v) for v in losses):
        raise RuntimeError("nonfinite training loss")
    # The unchanged scalar TensorFEM CG is a separate acceptance path. Report
    # accuracy separately from hardware ratios, including negative warm starts.
    count = getattr(args, "holdout", 2)
    test_p = cases(count, args.seed + 999999, device)
    refs = [mesh.solve(p) for p in test_p]
    truth = torch.stack([r[0] for r in refs])
    errors = None
    warm = []
    corrected = []
    pred = None
    if mode != "01":
        with torch.no_grad():
            pred = 0.01 * predict(model, test_p, mesh.nodes).double().reshape(count, -1)
        errors = ((pred - truth).norm(dim=1) / truth.norm(dim=1)).tolist()
        warm = [mesh.solve(p, x) for p, x in zip(test_p, pred)]
        corrected = [float((r[0] - t).norm() / t.norm()) for r, t in zip(warm, truth)]
        if not all(math.isfinite(v) and v <= 1e-7 for v in corrected):
            raise RuntimeError(
                "warm-start corrected solution differs from cold reference"
            )
    snapshot = None
    ablation = None
    if mode != "01" and hasattr(model, "observe"):
        with torch.no_grad():
            snapshot = 0.01 * model(
                test_p, mesh.nodes, snapshots_only=True
            ).double().flatten(1)
        compare = [mesh.solve(p, x) for p, x in zip(test_p, snapshot)]
        ablation = dict(
            relative_l2=((snapshot - truth).norm(dim=1) / truth.norm(dim=1)).tolist(),
            iterations=[r[1] for r in compare],
            corrected_error=[
                float((r[0] - t).norm() / t.norm()) for r, t in zip(compare, truth)
            ],
        )
        if not all(math.isfinite(v) and v <= 1e-7 for v in ablation["corrected_error"]):
            raise RuntimeError("snapshot-only warm-start validation failed")
    data = torch.cat([r[0] for r in results]).detach().cpu()
    digest = hashlib.sha256(
        ps.cpu().numpy().tobytes() + data.numpy().tobytes()
    ).hexdigest()
    if collect is not None:
        collect.update(displacement=data, parameters=ps.cpu())
    raw = None
    if getattr(args, "save_fields", False):
        raw = args.out.with_name(
            f"{args.out.stem}-{mode}-g{args.group}-b{batch}-s{args.seed}.npz"
        )
        raw.parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(
            parameters=ps.cpu().numpy(),
            displacement=data.numpy(),
            holdout_parameters=test_p.cpu().numpy(),
            holdout_truth=truth.cpu().numpy(),
        )
        if pred is not None:
            arrays["holdout_prediction"] = pred.cpu().numpy()
        if snapshot is not None:
            arrays["snapshot_prediction"] = snapshot.cpu().numpy()
        if pred is not None:
            # Export trained weights without pickle; persist the accepted online
            # window independently of the training group currently in memory.
            arrays.update(
                {
                    "weight_" + k: v.detach().cpu().numpy()
                    for k, v in model.state_dict().items()
                }
            )
            if hasattr(model, "observe"):
                arrays["window_parameters"] = model.params.cpu().numpy()
                arrays["window_scaled_fields"] = model.fields.cpu().numpy()
                arrays["window_mapping"] = model.mapping.cpu().numpy()
        np.savez_compressed(raw, **arrays)
    return dict(
        raw_fields=raw.name if raw else None,
        mode=mode,
        device=str(device),
        hardware=torch.cuda.get_device_name(device) if amp else "CPU",
        acceptance_mode=acceptance,
        gpu_total_memory_bytes=gpu_total,
        torch=str(torch.__version__),
        fem_pin=PIN,
        mesh=args.n,
        dofs=mesh.nd,
        cases=args.cases,
        seed=args.seed,
        group=args.group,
        width=args.width,
        steps_per_group=args.steps,
        fem_batch=batch,
        fem_layout=layout,
        check_every=check_every,
        model=getattr(args, "model", "coordinate"),
        timed_solves=0 if mode == "02" else args.cases,
        train_steps=len(losses) * args.steps,
        cumulative_steps=state["updates"],
        case_iterations=[v for r in results for v in r[1]],
        elapsed_s=elapsed,
        start_ns=start_ns,
        stop_ns=stop_ns,
        peak_allocated_bytes=peak,
        training_precision=("BF16 autocast" if amp else "FP32") if losses else None,
        max_relative_residual=max(v for r in results for v in r[2]),
        iterations=sum(sum(r[1]) for r in results),
        losses=losses,
        holdout_relative_l2=errors,
        holdout_cold_iterations=[r[1] for r in refs],
        holdout_warm_iterations=[r[1] for r in warm],
        holdout_corrected_error=corrected,
        snapshot_only=ablation,
        holdout_seed=args.seed + 999999,
        data_sha256=digest,
        gpu_pipeline_metrics=None,
        **energy,
    )


def reload_operator(record, archive):
    """Rebuild the trained model on CPU from its local numeric archive."""
    from types import SimpleNamespace

    model = make_model(
        SimpleNamespace(model=record["model"], width=record["width"]),
        torch.device("cpu"),
    )
    with np.load(archive, allow_pickle=False) as a:
        weights = {k: torch.from_numpy(a["weight_" + k]) for k in model.state_dict()}
        model.load_state_dict(weights, strict=True)
        if hasattr(model, "observe"):
            model.params = torch.from_numpy(a["window_parameters"])
            model.fields = torch.from_numpy(a["window_scaled_fields"])
            model.mapping = torch.from_numpy(a["window_mapping"])
    return model.eval()


def tune(args):
    """Time only equivalent campaigns. Never tune using the final evaluation seed."""
    trial = copy(args)
    trial.seed = args.seed + 100003
    trial.save_fields = False
    trial.fem_batch = 1
    reference = {}
    baseline = run(trial, "03", collect=reference)
    baseline["purpose"] = "calibration_reference"
    records = [baseline]
    batches = sorted({1, max(1, args.group // 2), args.group})
    requested = getattr(args, "fem_layout", "auto")
    layouts = ("split", "packed") if requested == "auto" else (requested,)
    candidates = [(1, "split")] + [
        (b, layout) for b in batches if b > 1 for layout in layouts
    ]
    table = {k: [] for k in candidates}
    counts = (
        "train_steps",
        "timed_solves",
        "seed",
        "group",
        "model",
        "steps_per_group",
        "width",
    )
    for repeat in range(args.tune_repeats):
        for key in candidates if repeat % 2 == 0 else candidates[::-1]:
            trial.fem_batch, trial.fem_layout = key
            measured = {}
            record = run(trial, "05", collect=measured)
            if any(record[k] != baseline[k] for k in counts) or not torch.equal(
                measured["parameters"], reference["parameters"]
            ):
                raise RuntimeError("tuning changed the work contract")
            x = reference["displacement"]
            diff = float(
                ((measured["displacement"] - x).norm(dim=1) / x.norm(dim=1)).max()
            )
            if not math.isfinite(diff) or diff > 1e-7:
                raise RuntimeError("batching changed a physical field")
            ref = np.asarray(baseline["holdout_relative_l2"])
            err = np.asarray(record["holdout_relative_l2"])
            if not np.isfinite(err).all() or not (err <= ref * 1.05 + 0.005).all():
                raise RuntimeError("tuning degraded holdout quality")
            record.update(
                purpose="calibration", max_field_difference=diff, repeat=repeat
            )
            table[key].append(record["elapsed_s"])
            records.append(record)
    seconds = {k: median(v) for k, v in table.items()}
    batch, layout = min(candidates, key=seconds.get)
    by_batch = {b: min(t for (k, _), t in seconds.items() if k == b) for b in batches}
    return records, dict(
        calibration_seed=trial.seed,
        evaluation_seed=args.seed,
        selected_fem_batch=batch,
        selected_fem_layout=layout,
        parallel_median_s=by_batch,
        layout_medians=[
            dict(fem_batch=k, fem_layout=name, seconds=value)
            for (k, name), value in seconds.items()
        ],
        repeats=args.tune_repeats,
        selection="minimum parallel median at fixed FEM and training work",
    )


def write_results(out, payload):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fem", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--acceptance",
        choices=["strict-80g", "explore-40g"],
        default=None,
        help="hardware gate (default strict-80g, or $A100_ACCEPTANCE)",
    )
    p.add_argument(
        "--numa-layout",
        default=None,
        help="CPU work-conserving layout, e.g. auto or fem=10,train=3,eval=3; "
        "dispatches to cpu/orchestrator.py. Default (unset) keeps the single-process path.",
    )
    p.add_argument("--numa-domains", type=int, default=16)
    p.add_argument("--soak-seconds", type=float, default=0.0)
    p.add_argument("--capacity", type=int, default=None)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--amp", action="store_true",
                   help="BF16 autocast for the CPU orchestrator training tasks")
    p.add_argument("--util-hz", type=float, default=2.0,
                   help="per-domain utilization sampling rate (>=1 Hz)")
    p.add_argument("--hard-timeout", type=float, default=7200,
                   help="orchestrator safety timeout (s)")
    p.add_argument("--regen-threshold", type=int, default=16,
                   help="regenerate more cases when the queue drops below this")
    p.add_argument("--serial", action="store_true",
                   help="enforce concurrency=1 (waste baseline: one domain active, rest idle)")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--cases", type=int, default=8)
    p.add_argument("--group", type=int, default=2)
    p.add_argument(
        "--fem-batch",
        type=int,
        help="1 uses original scalar CG, otherwise use independent PCG columns",
    )
    p.add_argument("--check-every", type=int, default=8)
    p.add_argument(
        "--fem-layout",
        choices=["auto", "split", "packed"],
        default="auto",
        help="05 calibrates both layouts in auto. Untuned auto and scalar CG use split.",
    )
    p.add_argument("--tune-repeats", type=int, default=3)
    p.add_argument("--model", choices=["coordinate", "physics"], default="coordinate")
    p.add_argument("--holdout", type=int, default=2)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--mode",
        choices=["01", "02", "03", "04", "05", "06", "07", "all"],
        default="all",
    )
    p.add_argument("--min-seconds", type=float, default=0)
    p.add_argument("--save-fields", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    if (
        min(
            args.group,
            args.cases,
            args.width,
            args.steps,
            args.tune_repeats,
            args.holdout,
            args.check_every,
        )
        <= 0
    ):
        p.error("positive workload required")
    if not math.isfinite(args.min_seconds) or args.min_seconds < 0:
        p.error("invalid duration")
    if args.fem_batch is not None and not 1 <= args.fem_batch <= args.group:
        p.error("expected 1 <= FEM batch <= group")
    if args.save_fields and args.mode in ("05", "all"):
        p.error("save fields in individual evaluation runs")
    if args.device == "cpu" and args.numa_layout is not None:
        import sys as _sys

        _cpu = str(Path(__file__).parent / "cpu")
        if _cpu not in _sys.path:
            _sys.path.insert(0, _cpu)
        import orchestrator as _orch

        if args.capacity is None:
            args.capacity = args.cases + (
                int(args.soak_seconds // 60 * 64) if args.soak_seconds else 0
            )
        _workers = _orch.parse_layout(args.numa_layout, args.numa_domains)
        # The orchestrator uses its out_dir as a working DIRECTORY (worker
        # logs, sockets, util.json time series, result.json). Keep that
        # separate from the final results file so --out stays a file path.
        _orch_dir = args.out.parent / (args.out.stem + "_orch")
        _sched = _orch.Scheduler(args, _orch_dir, _workers)
        _result = _sched.run()
        write_results(args.out, {"schema": "tensor-a100-demo/2",
                                 "records": [_result]})
        print(args.out)
        return
    modes = (
        ["05", "01", "02", "03", "04", "06", "07"]
        if args.mode == "all"
        else [args.mode]
    )
    records = []
    payload = {"schema": "tensor-a100-demo/2", "records": records}
    for mode in modes:
        if mode == "05":
            trials, selection = tune(args)
            records.extend(trials)
            payload["tuning"] = selection
            args.fem_batch = selection["selected_fem_batch"]
            args.fem_layout = selection["selected_fem_layout"]
        elif mode == "07":
            state = {}
            measured = 0.0
            while True:
                records.append(run(args, mode, state=state))
                measured += records[-1]["elapsed_s"]
                payload["soak"] = {
                    "timed_s": measured,
                    "requested_s": args.min_seconds,
                    "complete": measured >= args.min_seconds,
                    "updates": state["updates"],
                }
                write_results(args.out, payload)
                if measured >= args.min_seconds:
                    break
                args.seed += 1
        else:
            records.append(run(args, mode))
        write_results(args.out, payload)
    print(args.out)


if __name__ == "__main__":
    main()
