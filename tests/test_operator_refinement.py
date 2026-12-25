import pytest
torch = pytest.importorskip("torch")
from tensorphysics.operator_refinement import refine_operator


@pytest.mark.parametrize("n",[31,127,511])
def test_poisson(n):
    def op(v):
        p = torch.nn.functional.pad(v,(1,1))
        return (2*v-p[:-2]-p[2:])*(n+1)**2
    # Thomas elimination for the constant tridiagonal operator, O(n) storage.
    def correction(r):
        d = r.clone()/(n+1)**2
        for i in range(1,n):
            d[i] += (i/(i+1))*d[i-1]
        d[-1] *= n/(n+1)
        for i in range(n-2,-1,-1):
            d[i] = ((i+1)/(i+2))*(d[i]+d[i+1])
        return d
    grid = torch.arange(1,n+1,dtype=torch.float64)/(n+1)
    exact = torch.sin(torch.pi*grid)+0.1*torch.sin(7*torch.pi*grid)
    b = op(exact)
    result = refine_operator(op,correction,b,rtol=1e-10,maxiter=30)
    assert result.converged
    assert result.residual_norm <= 1e-10*float(b.norm())
    torch.testing.assert_close(result.x,exact,rtol=1e-7,atol=1e-9)


def test_stagnation():
    b = torch.ones(4,dtype=torch.float64)
    assert not refine_operator(lambda v:v,torch.zeros_like,b).converged
    assert refine_operator(lambda v:v,torch.zeros_like,b*0).converged


def test_invalid_correction():
    b = torch.ones(4,dtype=torch.float64)
    with pytest.raises(ValueError):
        refine_operator(lambda v:v,lambda v:v.double(),b)
