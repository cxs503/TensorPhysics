#!/usr/bin/env python3
"""INDEPENDENT recomputation of TP-NLS-CONSERVE reference invariants.

Written from scratch by the reviewer (m34915). Does NOT import run.py or the
TensorPhysics solver. Recomputes M0, P0, E0 on the n_x=256 grid using the same
discrete definitions, plus a high-resolution convergence cross-check and an
analytic continuous cross-check for mass.
"""
import numpy as np

def invariants_spectral(A, dx):
    n = len(A)
    k = 2.0*np.pi*np.fft.fftfreq(n, d=dx)
    Ahat = np.fft.fft(A)
    dA = np.fft.ifft(1j*k*Ahat)
    M = np.sum(np.abs(A)**2)*dx
    P = np.sum(np.imag(np.conj(A)*dA))*dx
    E = np.sum(0.5*np.abs(dA)**2 - 0.5*np.abs(A)**4)*dx
    return M, P, E, dA

L = 2.0*np.pi
print("Spectral-derivative invariants vs resolution (A0 real):")
for nx in (256, 512, 1024, 2048, 4096):
    dx = L/nx
    x = np.linspace(0, L, nx, endpoint=False)
    A0 = (1.0 + 0.1*np.exp(-x**2/0.5)).astype(complex)
    M, P, E, dA = invariants_spectral(A0, dx)
    imag_part = np.max(np.abs(np.imag(dA)))
    print(f"nx={nx:5d}  M={M:.12f}  P={P:.12e}  E={E:.12f}  max|Im(dA)|={imag_part:.3e}")

# Analytic continuous mass cross-check
try:
    from scipy.integrate import quad
    i1, _ = quad(lambda t: np.exp(-t**2/0.5), 0, 20)
    i2, _ = quad(lambda t: np.exp(-t**2), 0, 20)
    M_cont = 2*np.pi + 0.2*i1 + 0.01*i2
    print(f"\nAnalytic continuous M (tail->inf) = {M_cont:.12f}")
except Exception as e:
    print(f"\nscipy unavailable: {e}")

print("\nReference (case.json):")
print("  M0 = 6.4155249433")
print("  P0 = -3.0679615758e-05")
print("  E0 = -2.9969043914")
