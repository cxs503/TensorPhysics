import pytest
torch = pytest.importorskip("torch")
from tensorphysics.variable_diffusion import diffusion1d, diffusion_vcycle
from tensorphysics.pcg import pcg


@pytest.mark.parametrize("contrast",[1.,10.,1000.])
def test_layered_diffusion(contrast):
    n = 127
    face = torch.ones(n+1,dtype=torch.float64)
    face[(n+1)//2:] = contrast
    op = diffusion1d(face)
    # Unit boundary jump: move known right boundary into RHS.
    b = torch.zeros(n,dtype=face.dtype)
    b[-1] = face[-1]*(n+1)**2
    result = pcg(op,b,preconditioner=diffusion_vcycle(face),
                 rtol=1e-11,maxiter=1000)
    assert result.converged
    resistance = 1/face
    exact = resistance.cumsum(0)[:-1]/resistance.sum()
    torch.testing.assert_close(result.x,exact,rtol=1e-7,atol=1e-8)
    u = torch.cat((b.new_zeros(1),result.x,b.new_ones(1)))
    flux = face*(u[1:]-u[:-1])*(n+1)
    torch.testing.assert_close(flux,torch.ones_like(flux)*(n+1)/resistance.sum(),
                               rtol=1e-6,atol=1e-7)


def test_preconditioner_symmetry():
    gen = torch.Generator().manual_seed(751)
    face = torch.exp(torch.randn(64,dtype=torch.float64,generator=gen))
    a,b = [torch.randn(63,dtype=face.dtype,generator=gen) for _ in range(2)]
    m = diffusion_vcycle(face)
    torch.testing.assert_close(torch.dot(a,m(b)),torch.dot(m(a),b))
    assert torch.dot(a,m(a)) > 0
