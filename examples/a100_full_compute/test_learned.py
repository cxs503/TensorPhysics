"""Physical invariants, online assimilation and a fresh FEM holdout."""

import os
from pathlib import Path

import pytest
import torch
from learned import PhysicsOperator
from run import Elasticity, cases


def test_load_linear_operator():
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    mesh = Elasticity(Path(os.environ["TENSORFEM_SOURCE"]), 2, torch.device("cpu"))
    model = PhysicsOperator(32)
    p = cases(8, 1234, mesh.device)
    u = torch.stack([mesh.solve(row)[0] for row in p])
    model.capacity = 6
    model.observe(p[:4], u[:4])
    model.observe(p[4:], u[4:])
    torch.testing.assert_close(model.params, p[2:])
    torch.testing.assert_close(model.fields, u[2:] / 0.01)
    with pytest.raises(ValueError, match="mesh size"):
        model(p, mesh.nodes[1:])
    with pytest.raises(ValueError, match="mesh size"):
        model.observe(p, u[:, :-3])
    query = cases(5, 789, mesh.device)
    query[:, :2] = query[0, :2].clone()
    query[2, 2:] = query[0, 2:] + query[1, 2:]
    query[3] = query[0].clone()
    query[3, :2] *= 2
    query[4, 2:] = 0.0
    with torch.no_grad():
        pred = model(query, mesh.nodes)
    torch.testing.assert_close(pred[2], pred[0] + pred[1], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(pred[3], 0.5 * pred[0], rtol=1e-6, atol=1e-7)
    assert not pred[4].count_nonzero()
    assert not pred[:, mesh.nodes[:, 0] == 0].count_nonzero()


def test_closed_loop_and_ablation():
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    mesh = Elasticity(Path(os.environ["TENSORFEM_SOURCE"]), 2, torch.device("cpu"))
    model = PhysicsOperator(64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    train = cases(8, 1234, mesh.device)
    for i, p in enumerate(train.split(2)):
        labels = torch.stack([mesh.solve(row)[0] for row in p])
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            pred = model(p, mesh.nodes)
            loss = (
                (pred.float() - labels.reshape_as(pred).float() / 0.01).square().mean()
            )
            loss.backward()
            assert model.trunk[-1].weight.grad.norm() > 0
            assert model.branch[-1].weight.grad.norm() > 0
            optimizer.step()
        if i:
            torch.testing.assert_close(model.params, train[: 2 * i])
        model.observe(p, labels)

    test = cases(6, 42380, mesh.device)
    with torch.no_grad():
        hybrid = 0.01 * model(test, mesh.nodes).flatten(1)
        snapshot = 0.01 * model(test, mesh.nodes, snapshots_only=True).flatten(1)
    assert not torch.allclose(hybrid, snapshot)
    reference = [mesh.solve(p) for p in test]
    truth = torch.stack([r[0] for r in reference])
    errors = (hybrid - truth).norm(dim=1) / truth.norm(dim=1)
    assert errors.max() < 0.15
    warm = [mesh.solve(p, guess) for p, guess in zip(test, hybrid)]
    corrected = torch.stack([r[0] for r in warm])
    assert ((corrected - truth).norm(dim=1) / truth.norm(dim=1)).max() < 1e-7
    assert sum(r[1] for r in warm) < sum(r[1] for r in reference)
