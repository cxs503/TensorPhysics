"""Nonlinear multi-DOF added-mass coupling reference (CPU FP64, not CFD).

Common midpoint residual for partitioned accelerators and monolithic Newton.
Fluid added mass is constant SPD; structural restoring force is cubic.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.func import jacrev
from ..chain_ledger.stabilization import solve_interface


class CouplingFailure(RuntimeError):
    def __init__(self, message, history):
        super().__init__(message)
        self.history = history


class AddedMassSystem:
    """M_s a + k*q + c*q^3 = f; f = -A a (no damping or forcing)."""

    def __init__(self, mass, added, stiffness, cubic):
        self.m, self.A, self.k, self.c = [torch.as_tensor(z, dtype=torch.float64).clone()
                                         for z in (mass, added, stiffness, cubic)]
        self.n = self.m.numel()
        if (not self.n or self.m.shape != (self.n,) or self.k.shape != self.m.shape
                or self.c.shape != self.m.shape or self.A.shape != (self.n, self.n)
                or not all(z.device.type == 'cpu' and bool(torch.isfinite(z).all())
                           for z in (self.m, self.A, self.k, self.c))
                or not bool((self.m > 0).all() and (self.k > 0).all() and (self.c >= 0).all())
                or not torch.allclose(self.A, self.A.T, atol=1e-12, rtol=1e-12)
                or float(torch.linalg.eigvalsh(self.A).min()) < 0):
            raise ValueError('require positive diagonal mass/stiffness, cubic>=0, symmetric PSD added mass')
        self.wet_mass = torch.diag(self.m)+self.A

    def residual(self, z, q, v, dt):
        """Physical force residual [structure; fluid], batched over leading axes."""
        a, f = z.split(self.n, dim=-1)
        mid = q+.5*dt*v+.25*dt**2*a
        return torch.cat((self.m*a+self.k*mid+self.c*mid**3-f, f+a@self.A.T), -1)

    def jacobian(self, z, q, v, dt, *, backend='analytic', fd_step=1e-5):
        if backend == 'analytic':
            mid = q+.5*dt*v+.25*dt**2*z[:self.n]
            J = torch.diag(self.m+.25*dt**2*(self.k+3*self.c*mid.square()))
            I = torch.eye(self.n, dtype=z.dtype)
            return torch.cat((torch.cat((J,-I),1),torch.cat((self.A,I),1)),0)
        if backend == 'ad':
            return jacrev(self.residual)(z,q,v,dt)
        if backend != 'fd' or not math.isfinite(fd_step) or fd_step <= 0:
            raise ValueError('unknown backend or invalid FD step')
        h = fd_step*z.abs().clamp_min(1.)
        d = torch.diag(h)
        return ((self.residual(z+d,q,v,dt)-self.residual(z-d,q,v,dt))/(2*h[:,None])).T

    def energy(self, q, v):
        return float(.5*v@self.wet_mass@v+.5*(self.k*q.square()).sum()
                     +.25*(self.c*q.pow(4)).sum())

    def step(self, q, v, dt, *, method='analytic', tol=1e-10, max_iterations=80):
        """Solve the same physical residual; fail without modifying inputs."""
        if (any(z.shape != (self.n,) or z.dtype != torch.float64 or z.device.type != 'cpu'
                or not bool(torch.isfinite(z).all()) for z in (q,v))
                or not math.isfinite(dt) or dt <= 0 or not math.isfinite(tol) or tol <= 0
                or max_iterations < 1):
            raise ValueError('invalid state or controls')
        if method in ('none','aitken','iqn-ils'):
            adapter = _DryStructure(self,q,v,dt)
            def converged(a):
                at = torch.from_numpy(a)
                z = torch.cat((at,-self.A@at))
                return float(torch.linalg.vector_norm(self.residual(z,q,v,dt))) <= tol
            result = solve_interface(adapter, scheme=method, tol=tol*.01,
                                     max_iterations=max_iterations, convergence_test=converged)
            a = torch.from_numpy(result.acceleration.copy())
            z = torch.cat((a,-self.A@a))
            hist = dict(iterations=result.iterations, fixed_point_residuals=result.residual_history,
                        relaxation=result.relaxation_history, dry_iterations=adapter.dry_iterations,
                        divergent=result.divergent)
            if not result.converged:
                raise CouplingFailure('partitioned divergence or iteration cap', hist)
        elif method in ('analytic','fd','ad'):
            z = q.new_zeros(2*self.n)
            residuals = []
            for it in range(max_iterations+1):
                r = self.residual(z,q,v,dt)
                rn = float(torch.linalg.vector_norm(r))
                residuals.append(rn)
                if rn <= tol:
                    break
                if it == max_iterations or not math.isfinite(rn):
                    raise CouplingFailure('monolithic Newton failed', {'residuals':residuals})
                d = torch.linalg.solve(self.jacobian(z,q,v,dt,backend=method), -r)
                for ls in range(12):
                    trial = z+.5**ls*d
                    if float(torch.linalg.vector_norm(self.residual(trial,q,v,dt))) < rn:
                        z = trial
                        break
                else:
                    raise CouplingFailure('Newton line search failed', {'residuals':residuals})
            hist = dict(iterations=it,residuals=residuals)
            a = z[:self.n]
        else:
            raise ValueError('unknown method')
        rn = float(torch.linalg.vector_norm(self.residual(z,q,v,dt)))
        hist['physical_residual'] = rn
        if not math.isfinite(rn) or rn > tol:
            raise CouplingFailure('common physical residual failed',hist)
        vn = v+dt*a
        qn = q+.5*dt*(v+vn)
        mid, delta = .5*(q+qn), qn-q
        hist['energy_defect'] = self.energy(qn,vn)-self.energy(q,v)-float((self.c*mid*delta**3/4).sum())
        return qn,vn,hist


class _DryStructure:
    """Duck-typed interface to the existing solve_interface accelerator.

    Exact (to local numerical tolerance) dry nonlinear structural subsolve
    under lagged fluid force. No added mass in the dry mass operator.
    """
    def __init__(self, system,q,v,dt):
        self.n_dof = system.n
        self.m,self.A,self.k,self.c = [z.numpy() for z in (system.m,system.A,system.k,system.c)]
        self.base = (q+.5*dt*v).numpy()
        self.h = .25*dt**2
        self.dry_iterations = 0

    def residual(self,a):
        f = -self.A@a
        b = self.base
        x = (f-self.k*b-self.c*b**3)/(self.m+self.h*(self.k+3*self.c*b**2))
        for _ in range(30):
            mid = b+self.h*x
            r = self.m*x+self.k*mid+self.c*mid**3-f
            if np.linalg.norm(r,np.inf) <= 1e-13*max(1.,np.linalg.norm(f,np.inf)):
                return x-a
            x -= r/(self.m+self.h*(self.k+3*self.c*mid**2))
            self.dry_iterations += 1
        raise CouplingFailure('dry structural subsolve failed', {'dry_iterations':self.dry_iterations})
