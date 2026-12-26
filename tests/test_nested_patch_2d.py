"""Independent checks of aligned cell averages, adjoints and signed flux sums."""
import pytest

torch = pytest.importorskip("torch")
NestedPatch2D = pytest.importorskip("tensorphysics.grid_to_grid_remap.cartesian").NestedPatch2D


@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_area_restriction_and_adjoint(ratio, dtype):
    patch = NestedPatch2D((6, 9), (2, 7, 1, 4), ratio)
    rng = torch.Generator().manual_seed(751)
    coarse = torch.randn(2, 3, 6, 9, dtype=dtype, generator=rng)
    fine = torch.randn(2, 3, 5*ratio, 3*ratio, dtype=dtype, generator=rng).transpose(-1, -2)
    projected = patch.restrict(fine)
    torch.testing.assert_close(patch.restrict(patch.inject(coarse)), coarse[..., 1:4, 2:7])
    # Independent per-child slicing instead of the flattened implementation.
    oracle = sum(fine[..., j::ratio, i::ratio] for j in range(ratio)
                 for i in range(ratio)) / ratio**2
    torch.testing.assert_close(projected, oracle)
    lhs = (projected * coarse[..., 1:4, 2:7]).sum()
    rhs = (fine * patch.inject(coarse)).sum() / ratio**2
    torch.testing.assert_close(lhs, rhs)


def test_nested_integral_no_hidden_parent_and_autograd():
    a = NestedPatch2D((6, 7), (1, 5, 1, 4))
    b = NestedPatch2D(a.fine_shape, (2, 6, 1, 5), 3)
    x = torch.ones(a.shape, dtype=torch.float64)
    y = torch.full(a.fine_shape, 2., dtype=x.dtype)
    z = torch.full(b.fine_shape, 5., dtype=x.dtype, requires_grad=True)
    x[a.slices] = float("nan")
    y[b.slices] = float("nan")
    x.requires_grad_()
    y.requires_grad_()
    child = b.composite(y, z)
    merged = a.composite(x, child)
    area = 0.375
    integral = a.integral(x, child, cell_area=area)
    torch.testing.assert_close(integral, merged.sum() * area)
    assert integral.item() == (30 + 8*2 + 4*5) * area
    assert b.integral(y, z, cell_area=area/4).item() == (8*2 + 4*5) * area
    gx, gy, gz = torch.autograd.grad(merged.sum(), (x, y, z))
    torch.testing.assert_close(gx, torch.isfinite(x).double())
    torch.testing.assert_close(gy, torch.isfinite(y).double() / 4)
    torch.testing.assert_close(gz, torch.full_like(z, 1/36))
    assert torch.isnan(x[a.slices]).all() and torch.isnan(y[b.slices]).all()


def test_signed_reflux_location_and_total_per_component():
    p = NestedPatch2D((6, 8), (2, 6, 1, 4), 2)
    q = torch.zeros(2, *p.shape, dtype=torch.float64)
    lengths = {"west": 3, "east": 3, "south": 4, "north": 4}
    coarse = {k: q.new_ones(2, n) for k, n in lengths.items()}
    fine = {k: q.new_full((2, 3, 2*n), 1/6) for k, n in lengths.items()}
    # Three time substeps, two subfaces. Opposite sides must not cancel locally.
    fine["east"][0, 1, 4] += 2
    fine["west"][0, 0, 0] -= 2
    fine["north"][1, 2, 7] += 3
    coarse["south"][1, 1] += 1
    actual = p.reflux(q, coarse, fine, cell_area=0.5)
    expected = torch.zeros_like(q)
    expected[0, 3, 6] = 4
    expected[0, 1, 1] = -4
    expected[1, 4, 5] = 6
    expected[1, 0, 3] = -2
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
    torch.testing.assert_close(actual.sum((1, 2)) * 0.5, q.new_tensor([0, 2]))
    assert not q.any()


@pytest.mark.parametrize("ratio", [0, 1, 1.5, True])
def test_ratio_is_an_integer_at_least_two(ratio):
    with pytest.raises((TypeError, ValueError)):
        NestedPatch2D((5, 6), (1, 3, 1, 4), ratio)


@pytest.mark.parametrize("box", [(-1, 2, 0, 1), (1, 1, 1, 4), (0, 3, 1, 6)])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        NestedPatch2D((5, 6), box)


def test_reject_ghost_layers_broadcasts_and_incomplete_faces():
    p = NestedPatch2D((5, 6), (1, 4, 1, 4))
    a = torch.ones(5, 6)
    b = torch.ones(6, 6)
    with pytest.raises(ValueError):
        p.restrict(torch.ones(8, 8))
    with pytest.raises(ValueError):
        p.composite(a, b.unsqueeze(0))
    with pytest.raises(ValueError):
        p.composite(a, b.double())
    with pytest.raises(ValueError):
        p.integral(a, b, cell_area=0.)
    with pytest.raises(ValueError):
        p.reflux(a, {}, {})
    parent = {s: torch.zeros(3) for s in ("west", "east", "south", "north")}
    child = {s: torch.zeros(2, 6) for s in parent}
    with pytest.raises(ValueError):
        p.reflux(a, parent, {**child, "west": torch.zeros(3, 6)})
    with pytest.raises(ValueError):
        p.reflux(a, parent, {**child, "north": torch.zeros(2, 7)})
    with pytest.raises(ValueError):
        NestedPatch2D((5, 6), (0, 3, 1, 4)).reflux(a, parent, child)
    corrupted = torch.zeros(2, 6)
    corrupted[0, 3] = float("nan")
    with pytest.raises(FloatingPointError):
        p.reflux(a, parent, {**child, "east": corrupted})


def test_reflux_adjoint_accumulates_each_subface_once():
    patch = NestedPatch2D((5, 6), (1, 4, 1, 4), ratio=3)
    u = torch.zeros(patch.shape, dtype=torch.float64, requires_grad=True)
    parents = {key: u.new_zeros(3, requires_grad=True) for key in ("west", "east", "south", "north")}
    children = {key: u.new_zeros(2, 9, requires_grad=True) for key in parents}
    out = patch.reflux(u, parents, children, cell_area=0.25)
    weights = torch.arange(30, dtype=u.dtype).reshape(patch.shape)
    du, dp, df = torch.autograd.grad(out, (u, parents["west"], children["west"]), weights)
    torch.testing.assert_close(du, weights)
    torch.testing.assert_close(dp, -4 * weights[1:4, 0])
    torch.testing.assert_close(df, -dp.repeat_interleave(3).expand(2, -1))
