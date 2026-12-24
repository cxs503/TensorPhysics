#!/usr/bin/env python3
"""Check energy-drift time-dependence (m34915 reviewer).

The design-time note claims energy drift 0.168 over 200 steps, but the 2000-step
run gives 0.0206. Check whether the energy drift is oscillatory (non-monotonic)
by sampling the drift at multiple step counts.
"""
import numpy as np

L = 2.0*np.pi
nx = 256
dt = 0.01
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
    Ah = np.fft.fft(A) * np.exp(-0.5j*k**2*(0.5*dt))
    Ah = np.fft.ifft(Ah)
    Ah = Ah * np.exp(1j*np.abs(Ah)**2*dt)
    Ah = np.fft.fft(Ah) * np.exp(-0.5j*k**2*(0.5*dt))
    return np.fft.ifft(Ah)

M0, P0, E0 = invariants(A0)
A = A0.copy()
checkpoints = {200, 500, 1000, 1500, 2000}
print(f"{'steps':>6} {'dM':>12} {'dP':>12} {'dE':>12}  E(t)")
for step in range(1, 2001):
    A = ssf_step(A)
    if step in checkpoints:
        M, P, E = invariants(A)
        print(f"{step:>6} {abs(M-M0):>12.3e} {abs(P-P0):>12.3e} {abs(E-E0):>12.3e}  {E:.6f}")
