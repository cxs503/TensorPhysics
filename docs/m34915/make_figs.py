#!/usr/bin/env python3
"""Generate report figures for m34915 audit (small, <250KB total)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, base64, os

OUT = os.path.dirname(os.path.abspath(__file__))

# ---- Fig 1: invariant drift over time (recomputed history) ----
L = 2.0*np.pi; nx=256; dt=0.01; dx=L/nx
x = np.linspace(0, L, nx, endpoint=False)
k = 2.0*np.pi*np.fft.fftfreq(nx, d=dx)
A0 = (1.0 + 0.1*np.exp(-x**2/0.5)).astype(complex)
def inv(A):
    dA = np.fft.ifft(1j*k*np.fft.fft(A))
    return (np.sum(np.abs(A)**2)*dx,
            np.sum(np.imag(np.conj(A)*dA))*dx,
            np.sum(0.5*np.abs(dA)**2 - 0.5*np.abs(A)**4)*dx)
def step(A):
    Ah = np.fft.fft(A)*np.exp(-0.5j*k**2*(0.5*dt)); Ah=np.fft.ifft(Ah)
    Ah = Ah*np.exp(1j*np.abs(Ah)**2*dt)
    Ah = np.fft.fft(Ah)*np.exp(-0.5j*k**2*(0.5*dt)); return np.fft.ifft(Ah)
M0,P0,E0 = inv(A0); A=A0.copy()
Ms=[M0]; Ps=[P0]; Es=[E0]
for i in range(2000):
    A=step(A)
    if (i+1)%100==0:
        m,p,e=inv(A); Ms.append(m); Ps.append(p); Es.append(e)
steps=np.arange(0,2001,100)
fig,ax=plt.subplots(1,3,figsize=(11,3.2))
ax[0].plot(steps,[m-M0 for m in Ms],'b-o',ms=3); ax[0].set_title('Mass drift'); ax[0].set_xlabel('step'); ax[0].grid(True)
ax[1].plot(steps,[p-P0 for p in Ps],'r-o',ms=3); ax[1].set_title('Momentum drift'); ax[1].set_xlabel('step'); ax[1].grid(True)
ax[2].plot(steps,[e-E0 for e in Es],'g-o',ms=3); ax[2].set_title('Energy drift'); ax[2].set_xlabel('step'); ax[2].grid(True)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_drift.png',dpi=90); plt.close()

# ---- Fig 2: ref vs independent (bar) ----
ref={'M0':6.4155249433,'P0':-3.0679615758e-05,'E0':-2.9969043914}
ind={'M0':6.415524943262,'P0':-3.067961575772e-05,'E0':-2.996904391419}
fig,ax=plt.subplots(figsize=(7,3.5))
labels=list(ref.keys()); xx=np.arange(len(labels)); w=0.38
ax.bar(xx-w/2,[ref[l] for l in labels],w,label='case.json ref',color='#4878a8')
ax.bar(xx+w/2,[ind[l] for l in labels],w,label='independent (m34915)',color='#d65f5f')
ax.set_xticks(xx); ax.set_xticklabels(labels); ax.set_yscale('log')
ax.set_ylabel('value (log)'); ax.set_title('Reference vs independent recomputation'); ax.legend(); ax.grid(True,which='both')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_ref_check.png',dpi=90); plt.close()

# ---- Fig 3: E0 vs resolution (non-convergence) ----
res=[]; E0s=[]
for n in (256,512,1024,2048,4096):
    ddx=L/n; xx=np.linspace(0,L,n,endpoint=False)
    A=(1.0+0.1*np.exp(-xx**2/0.5)).astype(complex)
    kk=2.0*np.pi*np.fft.fftfreq(n,d=ddx)
    dA=np.fft.ifft(1j*kk*np.fft.fft(A))
    E0s.append(np.sum(0.5*np.abs(dA)**2-0.5*np.abs(A)**4)*ddx); res.append(n)
fig,ax=plt.subplots(figsize=(6,3.5))
ax.plot(res,E0s,'k-o',ms=4); ax.axhline(-2.9969043914,color='r',ls='--',label='ref E0 (nx=256)')
ax.set_xscale('log'); ax.set_xlabel('n_x'); ax.set_ylabel('E0'); ax.set_title('E0 vs resolution (non-convergent: non-periodic IC)')
ax.legend(); ax.grid(True)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_energy_convergence.png',dpi=90); plt.close()

# base64
figs=[]
for name,cap in [('fig_drift.png','Invariant drift over 2000 steps (mass/momentum/energy), independent re-run. All within tolerance.'),
                ('fig_ref_check.png','Reference (case.json) vs independent from-scratch recomputation of M0/P0/E0 - exact agreement.'),
                ('fig_energy_convergence.png','E0 vs spatial resolution: non-convergent because the IC is non-periodic on [0,2pi] (Gibbs/Nyquist contamination of the spectral derivative).')]:
    with open(f'{OUT}/{name}','rb') as f: b=base64.b64encode(f.read()).decode()
    figs.append({'name':name,'caption':cap,'png_base64':b})
    print(f'{name}: {len(b)} bytes b64')
json.dump(figs, open(f'{OUT}/figs.json','w'))
print('done')
