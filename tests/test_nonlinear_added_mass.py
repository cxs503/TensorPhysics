import numpy as np
import pytest
import torch
from examples.adnum_c20 import case,reference,trajectory,linear_anchor
from tensorphysics.fsi.nonlinear_added_mass import AddedMassSystem,CouplingFailure


@pytest.mark.parametrize('n',[4,16,64])
def test_jacobian(n):
    s,q,v=case(n,2.)
    z=torch.randn(2*n,dtype=q.dtype,generator=torch.Generator().manual_seed(42))
    a=s.jacobian(z,q,v,.1)
    for mode in ('fd','ad'):
        b=s.jacobian(z,q,v,.1,backend=mode)
        for r in (slice(None,n),slice(n,None)):
            for c in (slice(None,n),slice(n,None)):
                torch.testing.assert_close(a[r,c],b[r,c],rtol=1e-8,atol=1e-9)


@pytest.mark.parametrize('method',['analytic','fd','ad','aitken','iqn-ils'])
def test_same_physical_residual(method):
    s,q,v=case(4,2.)
    a,b,h=s.step(q,v,.025,method=method)
    c,d,_=s.step(q,v,.025)
    torch.testing.assert_close(a,c,rtol=1e-10,atol=1e-12)
    torch.testing.assert_close(b,d,rtol=1e-10,atol=1e-12)
    assert h['physical_residual']<=1e-10 and abs(h['energy_defect'])<1e-10


def test_weak_and_strong_partitioned():
    s,q,v=case(4,.2)
    _,_,h=s.step(q,v,.025,method='none')
    assert h['physical_residual']<=1e-10
    s,q,v=case(4,12.)
    q0,v0=q.clone(),v.clone()
    with pytest.raises(CouplingFailure): s.step(q,v,.025,method='none')
    assert torch.equal(q,q0) and torch.equal(v,v0)


def test_independent_linear_and_temporal():
    assert linear_anchor(16,2.)<1e-10
    s,q,v=case(16,2.);r=reference(s,q,v,.2)
    errors=[trajectory(s,q,v,'analytic',r,steps=n)['relative_error'] for n in (4,8,16)]
    assert min(np.log2(np.array(errors[:-1])/errors[1:]))>1.9


def test_no_ad_and_invalid(monkeypatch):
    import tensorphysics.fsi.nonlinear_added_mass as mod
    def forbidden(*a,**kw): raise AssertionError('AD called')
    monkeypatch.setattr(mod,'jacrev',forbidden)
    s,q,v=case(4,2.)
    for method in ('analytic','fd','aitken','iqn-ils'): s.step(q,v,.025,method=method)
    with pytest.raises(ValueError): AddedMassSystem([1.,1.],[[1.,2.],[2.,1.]],[1.,1.],[0.,0.])


def test_optional_physical_gate_and_legacy_default():
    from tensorphysics.chain_ledger.stabilization import solve_interface
    class P:
        n_dof = 1
        def residual(self,a): return 1.-a
    assert solve_interface(P()).iterations == 1
    assert solve_interface(P(), convergence_test=lambda a: True).iterations == 0
    result=solve_interface(P(),max_iterations=3,convergence_test=lambda a: False)
    assert not result.converged and result.iterations==3
