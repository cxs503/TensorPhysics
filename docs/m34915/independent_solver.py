#!/usr/bin/env python3
"""INDEPENDENT split-step Fourier NLS solver + drift check (m34915 reviewer).

Re-implements the Strang split-step from scratch (does NOT import the
TensorPhysics solver) and recomputes the mass/momentum/energy drift over 2000
steps. If the drift matches run.py's reported drift, the conservation result is
genuine physics, not a hardcoded/stub artifact.
"""
import numpy as np

L = 2.0*np.pi
nx = 256
dt = 0.01
n_steps = 2000
dx = L/nx
x = np.linspace(0, L, nx, endpoint=False)
k = 2.0*np.pi*np.fft.fftfreq(nx, d=dx)

A0 = (1.0 + 0.1*np.exp(-x**2/0.5)).astype(complex)

def invariants(A):
    Ahat = np.fft.fft(A)
    dA = np.fft.ifft(1j*k*Ahat)
    M = np.sum(np.abs(A)**2)*dx
    P = np.sum(np.imag(np.conj(A)*dA))*dx
    E = np.sum(0.5*np.abs(dA)**2 - 0.5*np.abs(A)**4)*dx
    return M, P, E

def ssf_step(A):
    # linear half-step
    Ah = np.fft.fft(A) * np.exp(-0.5j*k**2*(0.5*dt))
    Ah = np.fft.ifft(Ah)
    # nonlinear full-step
    Ah = Ah * np.exp(1j*np.abs(Ah)**2*dt)
    # linear half-step
    Ah = np.fft.fft(Ah) * np.exp(-0.5j*k**2*(0.5*dt))
    return np.fft.ifft(Ah)

M0, P0, E0 = invariants(A0)
A = A0.copy()
for _ in range(n_steps):
    A = ssf_step(A)
Mf, Pf, Ef = invariants(A)

dM = abs(Mf-M0); dP = abs(Pf-P0); dE = abs(Ef-E0)
print("INDEPENDENT solver drift (from scratch):")
print(f"  dM = {dM:.10e}   (run.py: 4.0945025148e-13)")
print(f"  dP = {dP:.10e}   (run.py: 3.2478197082e-05)")
print(f"  dE = {dE:.10e}   (run.py: 2.0595162483e-02)")
print(f"  M0={M0:.12f} P0={P0:.12e} E0={E0:.12f}")
print(f"  Mf={Mf:.12f} Pf={Pf:.12e} Ef={Ef:.12f}")
match = (abs(dM-4.0945025148175773e-13)<1e-15 and
         abs(dP-3.2478197082029634e-05)<1e-12 and
         abs(dE-0.020595162483301177)<1e-10)
print(f"  MATCHES run.py drift: {match}")
