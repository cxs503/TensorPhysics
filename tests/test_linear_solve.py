import pytest

torch = pytest.importorskip("torch")
from tensorphysics.linear_solve import solve_active_spd, solve_linear, jacobi  # noqa: E402
from tensorphysics.multigrid import poisson_nd  # noqa: E402


@pytest.mark.parametrize("method", ["pcg", "bicgstab", "gmres"])
@pytest.mark.parametrize("layout", ["dense", "coo", "csr", "callable"])
def test_linear_dispatch(method, layout):
    n = 12
    a = 4*torch.eye(n,dtype=torch.float64)
    a -= torch.diag(torch.ones(n-1,dtype=a.dtype),1)
    a -= torch.diag(torch.ones(n-1,dtype=a.dtype),-1)
    b = torch.arange(1,n+1,dtype=a.dtype)
    operator = {"dense":lambda:a, "coo":a.to_sparse,
                "csr":a.to_sparse_csr, "callable":lambda:lambda v:a@v}[layout]()
    result = solve_linear(operator,b,method=method,preconditioner=jacobi(a.diag()))
    assert result.converged
    assert result.residual_norm <= 1e-10*float(b.norm())
    torch.testing.assert_close(result.x,torch.linalg.solve(a,b),rtol=1e-8,atol=1e-9)


def test_invalid_inputs():
    b = torch.ones(3,dtype=torch.float64)
    with pytest.raises(ValueError):
        solve_linear(torch.eye(2,dtype=b.dtype),b)
    with pytest.raises(ValueError):
        solve_linear(lambda v:v,b,method="unknown")
    with pytest.raises(ValueError):
        jacobi(torch.zeros_like(b))


def test_active_spd_matches_dense_elimination():
    gen = torch.Generator().manual_seed(755)
    b = torch.randn(4, 3, generator=gen, dtype=torch.float64).T
    active = torch.arange(12).reshape(4, 3).T % 3 != 1
    fixed = torch.randn(b.shape, generator=gen, dtype=b.dtype)
    m = torch.randn(12, 12, generator=gen, dtype=b.dtype)
    a = m.T @ m + torch.eye(12, dtype=b.dtype)
    rows = active.flatten()
    rhs = b[active] - a[rows][:, ~rows] @ fixed[~active]
    expected = torch.linalg.solve(a[rows][:, rows], rhs)

    def apply(v):
        return (a @ v.flatten()).reshape(b.shape)

    diagonal = a.diag().reshape(b.shape).masked_fill(~active, 0.)
    result = solve_active_spd(apply, b.requires_grad_(), active, fixed=fixed,
                              diagonal=diagonal, rtol=1e-12)
    assert result.converged and not result.x.requires_grad
    assert result.residual_norm <= 1e-12 * float(rhs.norm())
    assert result.residual_norm == float((b.detach() - apply(result.x))[active].norm())
    torch.testing.assert_close(result.x[active], expected, rtol=1e-10, atol=1e-11)
    assert torch.equal(result.x[~active], fixed[~active])


def test_active_spd_poisson_3d():
    exact = torch.randn(7, 5, 6, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(4))
    active = torch.ones_like(exact, dtype=torch.bool)
    active[2:5, 1:4, 2:4] = False
    exact[~active] = 0.
    b = poisson_nd(exact)
    result = solve_active_spd(poisson_nd, b, active, rtol=1e-11)
    assert result.converged
    residual = (b - poisson_nd(result.x))[active].norm()
    assert result.residual_norm == float(residual)
    assert residual <= 1e-11 * b[active].norm()
    torch.testing.assert_close(result.x, exact, rtol=1e-9, atol=1e-10)
    assert torch.count_nonzero(result.x[~active]) == 0


def test_active_spd_initial_state_and_budget():
    active = torch.tensor([True, False, True])
    x = torch.tensor([1., -4., 5.], dtype=torch.float64)
    b = poisson_nd(x)
    opts = dict(fixed=x, maxiter=0, atol=1e-14)
    failed = solve_active_spd(poisson_nd, b, active, **opts)
    assert not failed.converged and failed.iterations == 0
    assert failed.residual_norm == float((b - poisson_nd(failed.x))[active].norm())
    guess = x.masked_fill(~active, float("nan"))
    result = solve_active_spd(poisson_nd, b, active, x0=guess, **opts)
    assert result.converged and result.iterations == 0
    assert torch.equal(result.x, x)
    assert torch.isnan(guess[~active]).all()


def test_active_spd_rechecks_residual_after_lifting():
    # Reduced PCG solves u=1 exactly, but adding the prescribed entries in
    # the full operator loses this unit to roundoff. Do not claim convergence.
    active = torch.tensor([True, False, False])
    fixed = torch.tensor([0., 1e16, -1e16], dtype=torch.float64)
    b = torch.tensor([1., 0., 0.], dtype=torch.float64)

    def apply(x):
        return torch.stack(((x[0] + x[1]) + x[2], x[1], x[2]))

    result = solve_active_spd(apply, b, active, fixed=fixed)
    assert result.x[0] == 1.
    assert not result.converged and result.residual_norm == 1.


def test_active_spd_rejects_invalid_fields():
    b = torch.ones(2, 3, dtype=torch.float64)
    active = b.bool()
    active[0, 0] = False
    for mask in (active.T, b, torch.zeros_like(active)):
        with pytest.raises(ValueError, match="active"):
            solve_active_spd(poisson_nd, b, mask)
    for kwargs in (dict(diagonal=-b), dict(diagonal=b * float("nan")),
                   dict(fixed=b.T), dict(fixed=b * float("inf")),
                   dict(x0=b.float()), dict(x0=b * float("nan"))):
        with pytest.raises(ValueError):
            solve_active_spd(poisson_nd, b, active, **kwargs)
    for op in (lambda x: x.T, lambda x: x.float(), lambda x: None):
        with pytest.raises(ValueError, match="operator output"):
            solve_active_spd(op, b, active)
    with pytest.raises(FloatingPointError):
        solve_active_spd(lambda x: x * float("nan"), b, active)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_active_spd_extreme_rhs_cannot_report_false_convergence(scale):
    b = torch.full((2,), scale, dtype=torch.float64)
    active = torch.ones_like(b, dtype=torch.bool)
    # Some backends have scaled norm implementations. A finite, accurate
    # result there is valid, but zero iterations cannot solve this system.
    try:
        result = solve_active_spd(lambda v: v, b, active, maxiter=0)
    except FloatingPointError as exc:
        assert "norm" in str(exc)
    else:
        assert not result.converged
        assert result.residual_norm == pytest.approx(2**0.5 * scale, rel=1e-12, abs=0.)


def test_active_spd_rechecks_tiny_residual_after_lifting():
    active = torch.tensor([True, True, False])
    b = torch.tensor([1e-200, 1., 0.], dtype=torch.float64)
    fixed = torch.tensor([0., 0., 1.], dtype=torch.float64)

    def apply(x):
        return torch.stack(((x[0] + x[2]) - x[2], x[1], x[2]))

    # The reduced initial guess is exact. Restoring the prescribed value
    # loses the first entry, leaving a tiny but nonzero active residual.
    try:
        result = solve_active_spd(apply, b, active, fixed=fixed, x0=b, rtol=0.)
    except FloatingPointError as exc:
        assert "norm" in str(exc)
    else:
        assert not result.converged
        assert result.residual_norm == pytest.approx(1e-200, rel=1e-12, abs=0.)


def test_active_spd_rejects_overflowed_stopping_threshold():
    b = torch.tensor([2., 2.], dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="threshold"):
        solve_active_spd(lambda x: x, b, torch.ones_like(b, dtype=torch.bool), rtol=1e308)
