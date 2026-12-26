"""Independent NumPy quadrature and SciPy direct-solve reference."""

import os
from pathlib import Path

import numpy as np
import torch
from run import Elasticity, cases, run
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

ROOT = Path(os.environ["TENSORFEM_SOURCE"])
torch.set_num_threads(1)


def independent(mesh, p):
    xyz = mesh.nodes.numpy()
    cells = mesh.cells.numpy()
    # HEX8 gradients in reference coordinates; engineering shear order xy,yz,zx.
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    )
    q = 1 / np.sqrt(3)
    rows = []
    cols = []
    values = []
    for cell in cells:
        x = xyz[cell]
        e = float(p[1] if x[:, 1].mean() >= 0.5 else p[0])
        lam = e * 0.3 / (1.3 * 0.4)
        mu = e / 2.6
        d = np.zeros((6, 6))
        d[:3, :3] = lam
        d[:3, :3] += 2 * mu * np.eye(3)
        d[3:, 3:] = mu * np.eye(3)
        k = np.zeros((24, 24))
        for a in (-q, q):
            for b in (-q, q):
                for c in (-q, q):
                    factors = 1 + signs * np.array([a, b, c])
                    dn = np.column_stack(
                        [
                            signs[:, i]
                            * np.prod(np.delete(factors, i, axis=1), axis=1)
                            / 8
                            for i in range(3)
                        ]
                    )
                    j = x.T @ dn
                    g = dn @ np.linalg.inv(j)
                    B = np.zeros((6, 24))
                    for i, (gx, gy, gz) in enumerate(g):
                        B[:, 3 * i : 3 * i + 3] = [
                            [gx, 0, 0],
                            [0, gy, 0],
                            [0, 0, gz],
                            [gy, gx, 0],
                            [0, gz, gy],
                            [gz, 0, gx],
                        ]
                    k += B.T @ d @ B * np.linalg.det(j)
        ed = (3 * cell[:, None] + np.arange(3)).ravel()
        rows.extend(np.repeat(ed, 24))
        cols.extend(np.tile(ed, 24))
        values.extend(k.ravel())
    K = coo_matrix((values, (rows, cols)), shape=(mesh.nd, mesh.nd)).tocsr()
    f = np.zeros((len(xyz), 3))
    # Each boundary face contributes one quarter of its area to each vertex.
    for cell in cells:
        face = cell[np.isclose(xyz[cell, 0], 1)]
        if len(face) == 4:
            f[face] += p[2:].numpy() / (4 * mesh.n**2)
    f = f.ravel()
    free = xyz[:, 0].repeat(3) > 0
    u = np.zeros(mesh.nd)
    u[free] = spsolve(K[free][:, free], f[free])
    reaction = K @ u - f
    assert np.linalg.norm(reaction.reshape(-1, 3).sum(0) + p[2:].numpy()) < 1e-10
    assert np.isclose(u @ K @ u, u @ f, rtol=1e-10)
    return u, f


def test_two_meshes():
    for n in (2, 4):
        m = Elasticity(ROOT, n, torch.device("cpu"))
        for p in cases(2, 44, m.device):
            u, _, r = m.solve(p)
            ref, f = independent(m, p)
            np.testing.assert_allclose(m.rhs(p).numpy(), f, atol=1e-16)
            assert np.linalg.norm(u.numpy() - ref) / np.linalg.norm(ref) < 1e-7
            assert r < 1e-8
            oracle = m.oracle(p)
            torch.testing.assert_close(u, oracle.displacement, rtol=1e-6, atol=1e-10)


def test_modes():
    from types import SimpleNamespace

    a = SimpleNamespace(
        fem=ROOT, n=2, device="cpu", seed=1234, width=32, cases=8, group=2, steps=4
    )
    s = run(a, "03")
    p = run(a, "04")
    h = run(a, "06")
    assert s["data_sha256"] == p["data_sha256"]
    assert s["losses"] == p["losses"]
    assert s["train_steps"] == p["train_steps"] == 16
    assert s["timed_solves"] == p["timed_solves"] == 8
    assert max(h["holdout_corrected_error"]) < 1e-7
    assert p["gpu_pipeline_metrics"] is None


def test_batched_against_independent_elements():
    for n in (2, 4):
        m = Elasticity(ROOT, n, torch.device("cpu"))
        params = cases(3, 86401, m.device)
        fields, counts, residuals = m.solve_batch(params)
        assert len(counts) == 3 and max(residuals) < 1e-8
        for p, u in zip(params, fields):
            ref, _ = independent(m, p)
            assert np.linalg.norm(u.numpy() - ref) / np.linalg.norm(ref) < 1e-7
        _, warm_steps, _ = m.solve_batch(params, fields)
        assert warm_steps == [0] * 3


def test_packed_stiffness_and_independent_solves():
    rng = torch.Generator().manual_seed(89219)
    for n in (2, 4):
        m = Elasticity(ROOT, n, torch.device("cpu"))
        params = cases(5, 2202, m.device)
        params[0, :2] = torch.tensor([0.25, 5.0])
        params[1, :2] = torch.tensor([5.0, 0.25])
        params[2, 2:] = 0
        params[3, :2] = 1
        m.prepare_packed()
        matrix = m.packed_csr
        assert matrix.shape == (m.nd + 3 * n * (n + 1), m.nd)
        assert matrix._nnz() == sum(k._nnz() for k in m.ks) + int(m.fixed.sum())
        for group in params.split(4):
            # Include arbitrary nonzero entries on the clamped face to
            # exercise identity rows, which PCG itself normally never sees.
            x = torch.randn((m.nd, len(group)), dtype=torch.float64, generator=rng)
            out = m.packed_operator(group)(x)
            expected = torch.stack(
                [m.operator(p)(v) for p, v in zip(group, x.T)], dim=1
            )
            torch.testing.assert_close(out, expected, atol=1e-13, rtol=1e-13)
            assert torch.equal(out[m.fixed], x[m.fixed])
            fields, steps, rel = m.solve_batch(group, packed=True)
            assert max(rel) < 1e-8
            for p, u, it in zip(group, fields, steps):
                ref, _ = independent(m, p)
                if not p[2:].any():
                    assert it == 0 and not u.any()
                else:
                    assert np.linalg.norm(u.numpy() - ref) / np.linalg.norm(ref) < 1e-7
            guess = fields.clone()
            guess[:, m.fixed] = 1
            check, warm_steps, _ = m.solve_batch(group, guess, packed=True)
            assert warm_steps == [0] * len(group)
            torch.testing.assert_close(check, fields, rtol=0, atol=0)
            assert m.packed_csr is matrix


def test_tuning_keeps_fixed_work_and_uses_separate_seed():
    from types import SimpleNamespace

    from run import tune

    args = SimpleNamespace(
        fem=ROOT,
        n=2,
        device="cpu",
        seed=515,
        width=32,
        cases=9,
        group=4,
        steps=2,
        tune_repeats=1,
    )
    results, plan = tune(args)
    assert {item["seed"] for item in results} == {plan["calibration_seed"]}
    assert plan["evaluation_seed"] == 515 != plan["calibration_seed"]
    assert {(r["timed_solves"], r["train_steps"]) for r in results} == {(9, 6)}
    assert {r["fem_batch"] for r in results} == {1, 2, 4}
    assert max(r["max_field_difference"] for r in results[1:]) < 1e-7
    assert plan["selected_fem_batch"] == min(
        plan["parallel_median_s"], key=plan["parallel_median_s"].get
    )
    assert {(r["fem_batch"], r["fem_layout"]) for r in results[1:]} == {
        (1, "split"),
        (2, "split"),
        (2, "packed"),
        (4, "split"),
        (4, "packed"),
    }
    fastest = min(results[1:], key=lambda r: r["elapsed_s"])
    assert plan["selected_fem_layout"] == fastest["fem_layout"]
    args.fem_layout = "packed"
    args.fem_batch = 4
    serial = run(args, "03")
    dual = run(args, "04")
    assert serial["fem_layout"] == dual["fem_layout"] == "packed"
    assert serial["data_sha256"] == dual["data_sha256"]
    assert serial["losses"] == dual["losses"]
    assert serial["timed_solves"] == dual["timed_solves"] == 9


def test_packed_measurements():
    from compare_packed import compare

    row = compare(ROOT, torch.device("cpu"), 2, 3, 6)
    assert row["extra_packed_tensor_bytes"] > 0
    assert [r["first"] for r in row["pairs"]] == ["split", "packed"] * 3
    assert row["median_split_over_packed"] > 0
    assert max(r["max_displacement_rel_l2"] for r in row["pairs"]) < 1e-7


def test_online_continuity_and_weights(tmp_path):
    from types import SimpleNamespace

    from run import predict, reload_operator

    args = SimpleNamespace(
        fem=ROOT,
        n=2,
        device="cpu",
        seed=17,
        width=32,
        cases=8,
        group=4,
        steps=2,
        model="physics",
        out=tmp_path / "soak.json",
        save_fields=True,
    )
    state = {}
    first = run(args, "07", state=state)
    args.seed += 1
    second = run(args, "07", state=state)
    assert first["cumulative_steps"] == 4 and second["cumulative_steps"] == 8
    assert len(state["model"].params) == 16
    assert first["data_sha256"] != second["data_sha256"]
    assert second["energy_j"] is None
    archive = tmp_path / second["raw_fields"]
    frozen = reload_operator(second, archive)
    with np.load(archive, allow_pickle=False) as a, torch.no_grad():
        p = torch.from_numpy(a["holdout_parameters"])
        ref = torch.from_numpy(a["holdout_prediction"])
        guess = 0.01 * predict(frozen, p, state["mesh"].nodes).double().flatten(1)
        torch.testing.assert_close(guess, ref, rtol=0, atol=0)
