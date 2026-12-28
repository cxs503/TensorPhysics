"""Energy, rigid motion and real mesh convergence for Vlasov elements."""
import numpy as np
import pytest
from scipy.linalg import solve
from tensorphysics.structural_mechanics.vlsov_beam import ThinWalledBeam7DOF

E,G,Iw,J,L,T = 210e9,81e9,1e-7,1e-6,10.,1e4

def block(h):
    dofs = [3,6,10,13]
    return ThinWalledBeam7DOF(h,E,G,.01,1e-6,1e-6,J,Iw).stiffness_matrix[np.ix_(dofs,dofs)]

@pytest.mark.parametrize("h", [.078125, .625, 1., 10.])
def test_torsion_energy_and_rigid_mode(h):
    k=block(h)
    assert np.allclose(k,k.T)
    assert np.linalg.norm(k@np.array([1.,0,1.,0])) <= 1e-12*np.linalg.norm(k)
    assert np.linalg.eigvalsh(k).min() >= -1e-12*np.linalg.norm(k)
    # Independent Gauss quadrature of energy of a cubic field.
    u=np.array([.2,-.1,.7,.3])
    p,w=np.polynomial.legendre.leggauss(4)
    z=(p+1)/2
    dtheta=((-6*z+6*z*z)*u[0]+(6*z-6*z*z)*u[2])/h+(1-4*z+3*z*z)*u[1]+(-2*z+3*z*z)*u[3]
    ddtheta=((-6+12*z)*u[0]+(6-12*z)*u[2])/h**2+((-4+6*z)*u[1]+(-2+6*z)*u[3])/h
    expected=h/2*np.dot(w,G*J*dtheta**2+E*Iw*ddtheta**2)
    assert u@k@u == pytest.approx(expected,rel=1e-12)

def test_fixed_free_actual_element_mesh_refinement():
    lam=np.sqrt(G*J/(E*Iw))
    x=np.linspace(0,L,2001)
    exact=T/(G*J)*(x-(np.sinh(lam*L)-np.sinh(lam*(L-x)))/(lam*np.cosh(lam*L)))
    errors=[]
    for n in [16,32,64,128]:
        h=L/n
        K=np.zeros((2*(n+1),2*(n+1)))
        for i in range(n):
            K[2*i:2*i+4,2*i:2*i+4]+=block(h)
        F=np.zeros(2*(n+1)); F[-2]=T
        u=np.zeros_like(F); u[2:]=solve(K[2:,2:],F[2:],assume_a="sym")
        j=np.minimum((x/h).astype(int),n-1); z=x/h-j
        theta=(1-3*z*z+2*z**3)*u[2*j]+h*(z-2*z*z+z**3)*u[2*j+1]+(3*z*z-2*z**3)*u[2*j+2]+h*(-z*z+z**3)*u[2*j+3]
        errors.append(np.linalg.norm(theta-exact)/np.linalg.norm(exact))
        assert (K@u-F)[0] == pytest.approx(-T,rel=1e-7)
        assert u@K@u == pytest.approx(T*u[-2],rel=1e-7)
    assert np.all(np.isfinite(errors))
    assert np.all(np.asarray(errors)>0)
    assert np.min(np.log2(np.asarray(errors[:-1])/errors[1:])) >= 1.8
    assert errors[-1] < 1e-5
