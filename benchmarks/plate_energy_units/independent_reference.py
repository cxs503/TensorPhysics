"""Independent numerical check of physical axisymmetric energy and crack mesh radius.
Not a checkout of TensorPhysics. Uses a direct FE assembly and dense solve for an
intact plate; cohesive energy is integrated independently by quadrature.
"""
import math
import numpy as np
from scipy.linalg import solve
from scipy.integrate import quad

# FE assembly in full azimuthal units, unlike the per-radian production assembly.
def plate(n=40, Gp=0.0):
    D=5e9/(12*(1-.3**2)); k=9810.; nu=.3; l=(D/k)**.25
    r=20*l*np.linspace(0,1,n+1)**1.6; a=.2*l
    Kb=np.zeros((2*(n+1),)*2); Kf=Kb.copy(); Ks=Kb.copy(); f=np.zeros(2*(n+1))
    xi, weights=np.polynomial.legendre.leggauss(10)
    def shapes(t,h):
        return (np.array([1-3*t*t+2*t**3,h*(t-2*t*t+t**3),3*t*t-2*t**3,h*(-t*t+t**3)]),
                np.array([(-6*t+6*t*t)/h,1-4*t+3*t*t,(6*t-6*t*t)/h,-2*t+3*t*t]),
                np.array([(-6+12*t)/h**2,(-4+6*t)/h,(6-12*t)/h**2,(-2+6*t)/h]))
    for e,(lo,hi) in enumerate(zip(r[:-1],r[1:])):
        h=hi-lo; inds=np.arange(2*e,2*e+4); ix=np.ix_(inds,inds)
        for x,w in zip(xi,weights):
            t=(x+1)/2; rr=lo+t*h; N,dN,ddN=shapes(t,h); measure=2*math.pi*rr*w*h/2
            B=np.stack([ddN,dN/rr]); Kb[ix]+=measure*D*(B.T@np.array([[1,nu],[nu,1]])@B)
            Kf[ix]+=measure*k*np.outer(N,N); Ks[ix]+=measure*Gp*np.outer(dN,dN)
        if lo<a:
            hload=min(hi,a)-lo
            for x,w in zip(xi,weights):
                rr=lo+(x+1)*hload/2; N,*_=shapes((rr-lo)/h,h)
                f[inds]+=2*math.pi*rr*w*hload/2*N/(math.pi*a*a)
    free=np.delete(np.arange(len(f)),1); K=Kb+Kf+Ks; P=1e5
    u=np.zeros_like(f); u[free]=solve(K[np.ix_(free,free)],P*f[free],assume_a='pos')
    W=.5*P*(f@u); terms=[.5*u@M@u for M in (Kb,Kf,Ks)]; U=sum(terms)
    print(f'intact n={n} Gp={Gp:g}: W={W:.12g} J U={U:.12g} J relative_closure={abs(W-U)/W:.3e}')
    assert abs(W-U)/W<1e-7
    # Source algebra: per-radian W omits first increment; squared energy integrals omit 1/2.
    source_old_W_one_step=0.0; source_old_U=U/math.pi
    corrected_W=2*math.pi*(W/(2*math.pi)); corrected_U=math.pi*(U/math.pi)
    print(f'  original expression one-step W={source_old_W_one_step:g}, U={source_old_U:.12g}; corrected W={corrected_W:.12g}, U={corrected_U:.12g}')
    assert abs(corrected_W-corrected_U)/W<1e-7

if __name__=='__main__':
    for n in (30,60):
        for gp in (0.,1e5): plate(n,gp)
    h=1.; gf=20.; peak=.7e6/6; pf=2*gf*h/peak; p0=1e-5*pf
    area_energy=quad(lambda p: peak*p/p0 if p<=p0 else peak*(pf-p)/(pf-p0),0,pf,points=[p0],epsabs=1e-12)[0]/h
    r=20*np.linspace(0,1,81)**1.6; rc=r[np.argmin(abs(r-.3))]
    before=area_energy*rc/(2*math.pi*.3)
    print(f'cohesive independent integral={area_energy:.12g} J/m^2; snapped radius/l={rc:.12g}; requested radius/l=0.3')
    print(f'old expression={before:.12g} J/m^2; azimuthal correction only={before*2*math.pi:.12g}; exact radius plus correction={area_energy:.12g}')
    assert abs(area_energy-gf)<1e-10
    assert abs(before-3.3640069910739094)<1e-10
