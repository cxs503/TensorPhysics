import pytest
torch = pytest.importorskip("torch")
from tensorphysics.implicit_solve import implicit_solve


@pytest.mark.parametrize("method",["pcg","bicgstab","gmres"])
def test_adjoint(method):
    gen = torch.Generator().manual_seed(751)
    q = torch.randn(6,6,dtype=torch.float64,generator=gen)
    a = (q.T@q+3*torch.eye(6,dtype=q.dtype) if method=="pcg"
         else q+8*torch.eye(6,dtype=q.dtype)).requires_grad_()
    b = torch.randn(6,dtype=q.dtype,generator=gen).requires_grad_()
    w = torch.randn(6,dtype=q.dtype,generator=gen)
    x = implicit_solve(a,b,method=method)
    ref = torch.linalg.solve(a,b)
    actual = torch.autograd.grad(x@w,(a,b))
    expected = torch.autograd.grad(ref@w,(a,b))
    torch.testing.assert_close(x,ref,rtol=1e-9,atol=1e-10)
    for u,v in zip(actual,expected):
        torch.testing.assert_close(u,v,rtol=1e-8,atol=1e-10)


def test_gradcheck():
    a = torch.tensor([[4.,1.],[-2.,5.]],dtype=torch.float64,requires_grad=True)
    b = torch.tensor([1.,2.],dtype=a.dtype,requires_grad=True)
    assert torch.autograd.gradcheck(implicit_solve,(a,b))


def test_nonconvergence():
    a = torch.eye(3,dtype=torch.float64)
    with pytest.raises(RuntimeError,match="implicit solve failed"):
        implicit_solve(a,torch.ones(3,dtype=a.dtype),maxiter=0)
