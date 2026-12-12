"""C20: matched nonlinear added-mass coupling campaign, with failure records."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path
import numpy as np
import scipy
import torch
from scipy.integrate import solve_ivp
from scipy.linalg import cho_factor, cho_solve, eigh
from tensorphysics.fsi.nonlinear_added_mass import AddedMassSystem, CouplingFailure

METHODS = ('none','aitken','iqn-ils','analytic','fd','ad')


def case(n,beta,linear=False):
    x = np.linspace(0,1,n)
    m = 1+.2*np.sin(2*np.pi*x)
    B = np.diag(.55+.45*x)+np.diag(np.full(n-1,.12),1)+np.diag(np.full(n-1,.12),-1)
    B *= beta/np.linalg.eigvalsh(B)[-1]
    A = np.sqrt(m[:,None]*m[None,:])*B
    s = AddedMassSystem(m,A,3+6*x, np.zeros(n) if linear else 20+40*x)
    q = torch.tensor(.2*np.cos(2*np.pi*x)+.05, dtype=torch.float64)
    v = torch.tensor(.15*np.sin(2*np.pi*x)+.03,dtype=torch.float64)
    return s,q,v


def reference(s,q,v,final):
    # Independent reduced ODE, eliminate fluid load exactly.
    k,c=s.k.numpy(),s.c.numpy()
    lu=cho_factor(s.wet_mass.numpy())
    def rhs(t,y):
        x,w=np.split(y,2)
        return np.r_[w,cho_solve(lu,-k*x-c*x**3)]
    sol=solve_ivp(rhs,(0,final),np.r_[q.numpy(),v.numpy()],method='DOP853',rtol=1e-12,atol=1e-14)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.y[:,-1]


def trajectory(s,q,v,method,ref,steps=8,final=.2):
    q,v=q.clone(),v.clone()
    initial=s.energy(q,v)
    rows=[]
    for i in range(steps):
        try:
            q,v,h=s.step(q,v,final/steps,method=method)
        except CouplingFailure as e:
            return dict(status='FAIL',reason=str(e),failed_step=i+1,history=rows,failure=e.history)
        rows.append(dict(step=i+1,**h,energy=s.energy(q,v)))
    state=torch.cat((q,v)).numpy()
    rel=float(np.linalg.norm(state-ref)/np.linalg.norm(ref))
    drift=max(abs(h['energy']/initial-1) for h in rows)
    defect=max(abs(h['energy_defect']) for h in rows)
    residual=max(h['physical_residual'] for h in rows)
    passed=rel<.005 and drift<.005 and defect<1e-10 and residual<=1e-10
    return dict(status='PASS' if passed else 'FAIL',relative_error=rel,energy_drift=drift,
                max_energy_defect=defect,max_residual=residual,
                iterations=sum(h['iterations'] for h in rows),history=rows,state=state.tolist())


def linear_anchor(n,beta):
    s,q,v=case(n,beta,linear=True)
    eig,U=eigh(np.diag(s.k.numpy()),s.wet_mass.numpy())
    w=np.sqrt(eig)
    b=U.T@s.wet_mass.numpy()@q.numpy();d=U.T@s.wet_mass.numpy()@v.numpy()
    final=.2
    exact=np.r_[U@(b*np.cos(w*final)+d*np.sin(w*final)/w),
                U@(-b*w*np.sin(w*final)+d*np.cos(w*final))]
    return float(np.linalg.norm(reference(s,q,v,final)-exact)/np.linalg.norm(exact))


def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,nargs='+',default=[4,16,64]);p.add_argument('--output',default='c20_evidence.json');a=p.parse_args()
    torch.set_num_threads(1)
    data=dict(schema='adnum-c20/1',scope='standalone reference with existing accelerator excerpt replay',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,machine=platform.machine(),dtype='float64',threads=1,local=[],paths=[],temporal=[],linear=[])
    for n in a.n:
        s,q,v=case(n,2.)
        z=torch.randn(2*n,dtype=q.dtype,generator=torch.Generator().manual_seed(42))*.2
        J=s.jacobian(z,q,v,.025)
        for backend in ('analytic','fd','ad'):
            s.jacobian(z,q,v,.025,backend=backend); samples=[]
            for _ in range(7):
                start=time.perf_counter();j=s.jacobian(z,q,v,.025,backend=backend);samples.append(time.perf_counter()-start)
            errs=[float(torch.linalg.vector_norm(j[r,c]-J[r,c])/torch.linalg.vector_norm(J[r,c])) for r in (slice(None,n),slice(n,None)) for c in (slice(None,n),slice(n,None))]
            assert max(errs)<1e-8
            data['local'].append(dict(n=n,backend=backend,seconds=samples,block_errors=errs))
        for beta in (.2,2.,12.):
            s,q,v=case(n,beta);ref=reference(s,q,v,.2)
            for method in METHODS:
                trajectory(s,q,v,method,ref);rows=[]
                for _ in range(5):
                    start=time.perf_counter();r=trajectory(s,q,v,method,ref);r['seconds']=time.perf_counter()-start;rows.append(r)
                data['paths'].append(dict(n=n,beta=beta,method=method,samples=rows))
                print(n,beta,method,[r['status'] for r in rows],round(1e3*statistics.median(r['seconds'] for r in rows),3),rows[-1].get('iterations',rows[-1].get('failure',{}).get('iterations')),flush=True)
                Path(a.output).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        data['linear'].append(dict(n=n,beta=2.,reference_error=linear_anchor(n,2.)))
    s,q,v=case(16,2.);ref=reference(s,q,v,.2)
    for steps in (4,8,16):
        data['temporal'].append(dict(steps=steps,**trajectory(s,q,v,'analytic',ref,steps=steps)))
    Path(a.output).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()
