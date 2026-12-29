"""TIS-04: real FP64 VJP checks, including LBM relaxation-time sensitivity."""
import unittest
import torch
from tensorphysics.gemm_vjp import collision_split

DT = torch.float64

def physical_case():
    c = torch.tensor([(x,y,z) for x in (-1,0,1) for y in (-1,0,1)
                      for z in (-1,0,1) if x*x+y*y+z*z<=2], dtype=DT)
    s = c.square().sum(1)
    # Construct weights in FP64 (torch.where scalar defaults can be FP32).
    w = torch.tensor([1/3 if n==0 else 1/18 if n==1 else 1/36 for n in s.tolist()], dtype=DT)
    P = torch.cat((torch.ones(1,19,dtype=DT),c.T))
    x,y,z = c.T
    A = w[:,None]*torch.stack((torch.ones_like(x),3*x,3*y,3*z,
             4.5*x*x-1.5,4.5*y*y-1.5,4.5*z*z-1.5,9*x*y,9*x*z,9*y*z),dim=1)
    gen = torch.Generator().manual_seed(20261229)
    f = (w[:,None,None]*(1+.05*torch.randn(19,4,3,generator=gen,dtype=DT))).transpose(1,2)
    g = torch.randn(f.shape,generator=gen,dtype=DT)
    return c,w,P,A,f,g

def matrix(A,tau):
    return torch.cat(((1-1/tau)*torch.eye(19,dtype=DT),A/tau),dim=1)

def physical_reference(f,c,w,tau):
    flat=f.reshape(19,-1)
    rho=flat.sum(0)
    u=c.T@flat/rho
    cu=c@u
    feq=w[:,None]*rho*(1+3*cu+4.5*cu.square()-1.5*u.square().sum(0))
    return (flat+(feq-flat)/tau).reshape_as(f)

def plain(f,P,M):
    flat=f.reshape(19,-1)
    r=P@flat
    x,y,z=r[1:]
    k=torch.stack((x*x,y*y,z*z,x*y,x*z,y*z))/r[0]
    return (M[0,0]*flat+M[:,19:23]@r+M[:,23:]@k).reshape_as(f)

class TestRelaxation(unittest.TestCase):
    def test_physical_forward_and_conservation(self):
        c,w,P,A,f,g=physical_case()
        for tau in (.55,.75,1.2):
            out=collision_split(f,P,matrix(A,tau))
            ref=physical_reference(f,c,w,tau)
            torch.testing.assert_close(out,ref,atol=1e-14,rtol=1e-12)
            torch.testing.assert_close(P@out.reshape(19,-1),P@f.reshape(19,-1),atol=1e-14,rtol=1e-12)

    def test_relaxation_gradient(self):
        c,w,P,A,f,g=physical_case()
        for tau0 in (.55,.75,1.2):
            tau=torch.tensor(tau0,dtype=DT,requires_grad=True)
            loss=(collision_split(f,P,matrix(A,tau))*g).sum()
            ad,=torch.autograd.grad(loss,tau)
            ref,=torch.autograd.grad((physical_reference(f,c,w,tau)*g).sum(),tau)
            h=1e-5
            fd=((physical_reference(f,c,w,tau0+h)-physical_reference(f,c,w,tau0-h))*g).sum()/(2*h)
            torch.testing.assert_close(ad,ref,atol=1e-12,rtol=1e-12)
            torch.testing.assert_close(ad,fd,atol=1e-10,rtol=1e-7)

    def test_all_operand_gradients_noncontiguous(self):
        c,w,P,A,f,g=physical_case()
        # Test every subset of requested gradients. Compare exact split expression autograd.
        for mask in range(1,8):
            args=[x.detach().requires_grad_(bool(mask & (1<<i))) for i,x in enumerate((f,P,matrix(A,.75)))]
            requested=[x for x in args if x.requires_grad]
            actual=torch.autograd.grad(collision_split(*args),requested,g)
            expected=torch.autograd.grad(plain(*args),requested,g)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

if __name__=='__main__':
    unittest.main()
