"""Non-finite scientific evidence must never become a green gate."""
import pytest
import torch

from gradcheck_kit import (
    check_shape_param_grad, geometry_gate_check, rel_error, shape_param_fd_sweep,
)


@pytest.mark.parametrize("which", ["ad", "fd"])
def test_nonfinite_vector_gradient(which):
    x = torch.tensor([-1.0], dtype=torch.float64)
    bad = x.sqrt()
    good = torch.ones_like(x)
    ad, fd = (bad, good) if which == "ad" else (good, bad)
    with pytest.raises(AssertionError, match="non-finite"):
        rel_error(ad, fd)


def test_finite_vector_control():
    x = torch.tensor([2.0, 4.0], dtype=torch.float64)
    assert rel_error(x, x) == 0.0
    assert rel_error(x, x * 0.5) == 0.5
    assert rel_error(x * 0.0, x * 0.0) == 0.0


@pytest.mark.parametrize("which", ["forward", "ad"])
def test_nonfinite_shape_sweep(which):
    def drag(values, dtype):
        x = torch.tensor(values["r"], dtype=torch.float64)
        return (-x).sqrt() if which == "forward" else x.square()

    def ad(dtype):
        x = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        y = (-x).sqrt() if which == "ad" else x.square()
        return {"r": float(torch.autograd.grad(y, x)[0])}

    with pytest.raises(AssertionError, match="non-finite"):
        shape_param_fd_sweep(drag, ad, ("r",), {"r": 1.0})


def test_nan_cell_cannot_be_hidden_by_an_earlier_finite_error():
    nan = float(torch.tensor(-1.0, dtype=torch.float64).sqrt())
    with pytest.raises(AssertionError, match="non-finite"):
        check_shape_param_grad({"r": {0.01: 0.001, 0.001: nan}})


def test_finite_shape_control():
    assert check_shape_param_grad({"r": {0.01: 0.001}}) == 0.001
    with pytest.raises(AssertionError):
        check_shape_param_grad({"r": {0.01: 0.02}})


@pytest.mark.parametrize("key", ["cb", "l_over_d", "nabla"])
def test_nonfinite_geometry(key):
    values = dict(cb=0.6, l_over_d=8.0, nabla=0.7,
                  cb_ref=0.6, l_over_d_ref=8.0, nabla_ref=0.7)
    values[key] = float(torch.tensor(-1.0, dtype=torch.float64).sqrt())
    with pytest.raises(AssertionError, match="non-finite"):
        geometry_gate_check(**values)


def test_finite_geometry_control():
    assert geometry_gate_check(cb=0.6, l_over_d=8.0, nabla=0.7,
                               cb_ref=0.6, l_over_d_ref=8.0, nabla_ref=0.7) == {
        "cb_rel": 0.0, "l_over_d_rel": 0.0, "nabla_rel": 0.0,
    }
