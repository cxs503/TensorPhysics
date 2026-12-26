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
