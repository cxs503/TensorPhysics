"""Unit tests for the shared differentiable GEMM/VJP module (W1-AG-01).

For each of the three products the tests assert:

(i)   the FP64 forward agrees with a plain (non-``Function``) reference
      implementation to a relative difference <= 1e-12;
(ii)  the explicit VJP agrees with a centred directional finite difference to a
      relative L2 <= 1e-5, over several shapes and random directions
      (via :mod:`tests.gradcheck_kit`, the series-wide convention);
(iii) a negative control: a deliberately perturbed VJP must *fail* the same
      finite-difference comparison, so the check is not vacuous.

The module is test-only here; the solver-native implementations are exercised
separately by the measurement script in ``benchmarks/gemm_vjp_step``.
"""
import pytest
torch = pytest.importorskip("torch")

from tensorphysics.gemm_vjp import (
    axis_contraction,
    collision_split,
    local_matrix_product,
)
from gradcheck_kit import check_gradient, rel_error

FWD_RTOL = 1e-12
GRAD_TOL = 1e-5


# --------------------------------------------------------------------------- #
# plain FP64 references (the "naive" implementations the forward is checked against)
# --------------------------------------------------------------------------- #
def _ref_collision(f, P, M):
    f2 = f.reshape(19, -1)
    rho_j = torch.mm(P, f2)
    jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
    k = torch.stack([jx * jx, jy * jy, jz * jz,
                     jx * jy, jx * jz, jy * jz]) / rho_j[0]
    return (f2 * M[0, 0] + torch.mm(M[:, 19:23], rho_j)
            + torch.mm(M[:, 23:], k)).reshape(f.shape)


def _ref_axis(values, operator):
    return torch.einsum("...i,ki->...k", values, operator)


def _ref_local(matrix, rhs):
    return torch.bmm(matrix, rhs)


def _rel_l2(a, b):
    return float((a - b).norm() / b.norm())


# --------------------------------------------------------------------------- #
# (i) forward vs plain reference
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("nz,ny,nx", [(8, 8, 8), (5, 7, 11), (1, 1, 19)])
def test_collision_forward(nz, ny, nx):
    gen = torch.Generator().manual_seed(751)
    P = torch.randn(4, 19, generator=gen, dtype=torch.float64)
    M = torch.randn(19, 29, generator=gen, dtype=torch.float64)
    f = torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    got = collision_split(f, P, M)
    ref = _ref_collision(f, P, M)
    assert _rel_l2(got, ref) <= FWD_RTOL


@pytest.mark.parametrize("shape", [(12,), (8, 5, 12), (4, 6, 3, 12)])
def test_axis_forward(shape):
    gen = torch.Generator().manual_seed(752)
    values = torch.randn(*shape, generator=gen, dtype=torch.float64)
    operator = torch.randn(7, shape[-1], generator=gen, dtype=torch.float64)
    got = axis_contraction(values, operator)
    ref = _ref_axis(values, operator)
    assert _rel_l2(got, ref) <= FWD_RTOL


@pytest.mark.parametrize("b,r,c,ff", [(6, 9, 4, 3), (1, 5, 5, 5), (3, 7, 2, 11)])
def test_local_forward(b, r, c, ff):
    gen = torch.Generator().manual_seed(753)
    matrix = torch.randn(b, r, c, generator=gen, dtype=torch.float64)
    rhs = torch.randn(b, c, ff, generator=gen, dtype=torch.float64)
    got = local_matrix_product(matrix, rhs)
    ref = _ref_local(matrix, rhs)
    assert _rel_l2(got, ref) <= FWD_RTOL


# --------------------------------------------------------------------------- #
# (ii) VJP vs centred directional finite difference
# --------------------------------------------------------------------------- #
def _collision_objective(f, P, M, g):
    return lambda x: torch.sum(collision_split(x, P, M) * g)


@pytest.mark.parametrize("nz,ny,nx", [(6, 6, 6), (4, 5, 7)])
def test_collision_vjp_vs_fd(nz, ny, nx):
    gen = torch.Generator().manual_seed(754)
    P = torch.randn(4, 19, generator=gen, dtype=torch.float64)
    M = torch.randn(19, 29, generator=gen, dtype=torch.float64)
    f = torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    g = torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    # autograd of the module against a centred FD sweep of the same objective.
    leaf = f.clone().requires_grad_(True)
    (ad,) = torch.autograd.grad(collision_split(leaf, P, M), leaf, g)
    sweep = check_gradient(_collision_objective(f, P, M, g), f,
                           tol=GRAD_TOL, name="collision")
    # the module VJP must match the autograd of the plain reference too
    ref_leaf = f.clone().requires_grad_(True)
    (ref_ad,) = torch.autograd.grad(torch.sum(_ref_collision(ref_leaf, P, M) * g), ref_leaf)
    assert _rel_l2(ad, ref_ad) <= 1e-12
    assert min(sweep.values()) <= GRAD_TOL


def test_axis_vjp_vs_fd():
    gen = torch.Generator().manual_seed(755)
    values = torch.randn(8, 5, 12, generator=gen, dtype=torch.float64)
    operator = torch.randn(7, 12, generator=gen, dtype=torch.float64)
    gv = torch.randn(8, 5, 7, generator=gen, dtype=torch.float64)

    def objective(x):
        return torch.sum(axis_contraction(x, operator) * gv)

    leaf = values.clone().requires_grad_(True)
    (ad,) = torch.autograd.grad(axis_contraction(leaf, operator), leaf, gv)
    sweep = check_gradient(objective, values, tol=GRAD_TOL, name="axis-values")
    assert min(sweep.values()) <= GRAD_TOL
    # operator operand VJP
    a_leaf = operator.clone().requires_grad_(True)
    (da,) = torch.autograd.grad(axis_contraction(values, a_leaf), a_leaf, gv)
    ref_da = torch.einsum("...k,...i->ki", gv, values)
    assert _rel_l2(da, ref_da) <= 1e-12


def test_local_vjp_vs_fd():
    gen = torch.Generator().manual_seed(756)
    matrix = torch.randn(6, 9, 4, generator=gen, dtype=torch.float64)
    rhs = torch.randn(6, 4, 3, generator=gen, dtype=torch.float64)
    gY = torch.randn(6, 9, 3, generator=gen, dtype=torch.float64)

    def objective(x):
        return torch.sum(local_matrix_product(matrix, x) * gY)

    leaf = rhs.clone().requires_grad_(True)
    (ad,) = torch.autograd.grad(local_matrix_product(matrix, leaf), leaf, gY)
    sweep = check_gradient(objective, rhs, tol=GRAD_TOL, name="local-rhs")
    assert min(sweep.values()) <= GRAD_TOL
    # matrix operand VJP
    m_leaf = matrix.clone().requires_grad_(True)
    (dm,) = torch.autograd.grad(local_matrix_product(m_leaf, rhs), m_leaf, gY)
    ref_dm = torch.bmm(gY, rhs.transpose(1, 2))
    assert _rel_l2(dm, ref_dm) <= 1e-12


# --------------------------------------------------------------------------- #
# (iii) negative control: a perturbed VJP must fail the FD comparison
# --------------------------------------------------------------------------- #
def _centred_fd_objective(objective, x, h=1e-5):
    """Full centred finite-difference gradient of a scalar objective at ``x``."""
    fd = torch.zeros_like(x)
    for i in range(x.numel()):
        fp = x.clone(); fm = x.clone()
        fp.reshape(-1)[i] += h; fm.reshape(-1)[i] -= h
        fd.reshape(-1)[i] = (objective(fp) - objective(fm)) / (2 * h)
    return fd


def test_perturbed_collision_vjp_fails():
    gen = torch.Generator().manual_seed(757)
    P = torch.randn(4, 19, generator=gen, dtype=torch.float64)
    M = torch.randn(19, 29, generator=gen, dtype=torch.float64)
    f = torch.randn(19, 6, 6, 6, generator=gen, dtype=torch.float64)
    g = torch.randn(19, 6, 6, 6, generator=gen, dtype=torch.float64)

    def objective(x):
        return torch.sum(collision_split(x, P, M) * g)

    leaf = f.clone().requires_grad_(True)
    (true_vjp,) = torch.autograd.grad(collision_split(leaf, P, M), leaf, g)
    perturbed = 1.5 * true_vjp          # deliberately wrong VJP
    fd = _centred_fd_objective(objective, f)
    # the perturbed VJP must be caught by the centred FD comparison
    assert rel_error(perturbed, fd) > GRAD_TOL
    # and the unperturbed one must pass (sanity: the check is not vacuous)
    assert rel_error(true_vjp, fd) <= GRAD_TOL


def test_perturbed_axis_vjp_fails():
    gen = torch.Generator().manual_seed(758)
    values = torch.randn(8, 5, 12, generator=gen, dtype=torch.float64)
    operator = torch.randn(7, 12, generator=gen, dtype=torch.float64)
    gv = torch.randn(8, 5, 7, generator=gen, dtype=torch.float64)

    def objective(x):
        return torch.sum(axis_contraction(x, operator) * gv)

    leaf = values.clone().requires_grad_(True)
    (ad,) = torch.autograd.grad(axis_contraction(leaf, operator), leaf, gv)
    # scale the true VJP by 0.5 -> must fail
    perturbed = 0.5 * ad
    h = 1e-5
    fd = torch.zeros_like(values)
    for i in range(values.numel()):
        fp = values.clone(); fm = values.clone()
        fp.reshape(-1)[i] += h; fm.reshape(-1)[i] -= h
        fd.reshape(-1)[i] = (objective(fp) - objective(fm)) / (2 * h)
    assert rel_error(perturbed, fd) > GRAD_TOL


# --------------------------------------------------------------------------- #
# (iv) pinned measurement shape: the local product is a plain bmm
# --------------------------------------------------------------------------- #
def test_local_pinned_shape_forward_and_vjp():
    """Pinned AG-01 measurement shape (128, 6, 4) x (128, 4, 3): the forward and
    both-operand VJP of the (plain-bmm) local product match the reference, so the
    optimization (no custom ``autograd.Function`` wrapper) keeps the exact VJP."""
    gen = torch.Generator().manual_seed(759)
    matrix = torch.randn(128, 6, 4, generator=gen, dtype=torch.float64)
    rhs = torch.randn(128, 4, 3, generator=gen, dtype=torch.float64)
    gY = torch.randn(128, 6, 3, generator=gen, dtype=torch.float64)

    # forward is bit-identical to the native bmm
    got = local_matrix_product(matrix, rhs)
    assert _rel_l2(got, torch.bmm(matrix, rhs)) <= FWD_RTOL

    # rhs-operand VJP (the measurement's differentiable input)
    leaf = rhs.clone().requires_grad_(True)
    (dX,) = torch.autograd.grad(local_matrix_product(matrix, leaf), leaf, gY)
    ref_dX = torch.bmm(matrix.transpose(1, 2), gY)
    assert _rel_l2(dX, ref_dX) <= 1e-12

    # matrix-operand VJP
    m_leaf = matrix.clone().requires_grad_(True)
    (dA,) = torch.autograd.grad(local_matrix_product(m_leaf, rhs), m_leaf, gY)
    ref_dA = torch.bmm(gY, rhs.transpose(1, 2))
    assert _rel_l2(dA, ref_dA) <= 1e-12
