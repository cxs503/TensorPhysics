import pytest
torch = pytest.importorskip("torch")
from tensorphysics.implicit_operator import implicit_operator


def diffusion(k,v):
    p = torch.nn.functional.pad(v,(1,1))
    flux = k*(p[1:]-p[:-1])
    return flux[:-1]-flux[1:]


def test_material_gradient():
    n = 12
    k = torch.linspace(1,3,n+1,dtype=torch.float64).requires_grad_()
    b = torch.linspace(0.1,1,n,dtype=k.dtype).requires_grad_()
    x = implicit_operator(k,b,diffusion,diffusion,method="pcg")
    eye = torch.eye(n,dtype=k.dtype)
    a = torch.stack([diffusion(k,v) for v in eye],dim=1)
    ref = torch.linalg.solve(a,b)
    actual = torch.autograd.grad(x.square().sum(),(k,b))
    expected = torch.autograd.grad(ref.square().sum(),(k,b))
    torch.testing.assert_close(x,ref,rtol=1e-9,atol=1e-10)
    for u,v in zip(actual,expected):
        torch.testing.assert_close(u,v,rtol=1e-8,atol=1e-9)


def test_nonsymmetric_gradcheck():
    def op(t,v):
        return t.reshape(2,2)@v
    def adj(t,v):
        return t.reshape(2,2).T@v
    t = torch.tensor([4.,1.,-2.,5.],dtype=torch.float64,requires_grad=True)
    b = torch.ones(2,dtype=t.dtype,requires_grad=True)
    assert torch.autograd.gradcheck(lambda a,r: implicit_operator(a,r,op,adj),(t,b))


def test_nonconvergence():
    b = torch.ones(3,dtype=torch.float64)
    with pytest.raises(RuntimeError,match="forward solve"):
        implicit_operator(b,b,lambda t,v:v,lambda t,v:v,maxiter=0)
