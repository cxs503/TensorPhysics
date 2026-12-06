# -*- coding: utf-8 -*-
"""The SIMP problem as a torch-autograd function of the design.

Every gradient in this package is written by hand, and each one belongs to a
single functional.  :func:`.sensitivity.adjoint_sensitivity` differentiates the
compliance, whose adjoint state is the displacement itself; the linear filter
and the projection are transposed by hand in :func:`.density_filter.filter_sensitivity`
and :func:`.filter_chain.adjoint_sensitivity_chain`.  An objective that is not
the compliance -- the displacement of the loaded node, a stress, a sum over
several load cases -- has no gradient in this package, and giving it one means
deriving and verifying an adjoint of its own.

This module states the same discrete problem in torch, so that the gradient of
any scalar objective comes from autograd::

    rho -- linear filter --> rho_tilde -- projection --> rho_p
    E_e = Emin + rho_p,e ** penal * (E0 - Emin)
    K(E) u = F        on the free degrees of freedom
    J    = any scalar function of u

The physics is not written a second time.  The element stiffness and the DOF
table are those of :class:`.fem2d.Q4Mesh`, the operators of the regularisation
are those of a :class:`.filter_chain.FilterChain` or a
:class:`.density_filter.DensityFilter`.  What differs from the NumPy path is
the linear solve: the reduced matrix is assembled densely by a scatter-add,
which is where the derivative with respect to the element moduli attaches, and
is solved with ``torch.linalg.solve``.  The backward of that solve is a solve
with the transposed matrix -- the discrete adjoint -- with the gradient of the
objective as its load, for every objective.

Scope: a dense direct solve costs ``O(n_free**2)`` memory and ``O(n_free**3)``
time, and a gradient a second solve of the same size, where the sparse path of
:mod:`.fem2d` costs its fill-in.  That is fine on the meshes of the
verification suite and not meant to replace the sparse solver on a production
mesh.  An exactly singular reduced matrix raises ``torch.linalg.LinAlgError``
where the NumPy path returns ``None``.

Verified (2026-12-07, CPU, ``tests/test_simp_torch_path.py``): on the 12x6
cantilever of the suite, under each of the five regularisations of
:func:`.filter_chain.make_filter_chain`, the compliance, the displacements and the
autograd compliance gradient agree with the SciPy path to 9.2e-14, 9.3e-14 and
2.6e-13, relative to the largest component.  The deflection of an unloaded node and
the strain energy of one element, neither of which has a gradient in this package,
agree with an adjoint derived for that objective to 1.9e-13 and 7.0e-14 and with the
central difference of ``tests/gradcheck_kit.py`` to 1.3e-8 and 1.1e-8 at its best
step; the kit rejects the compliance gradient offered in their place (2.0).  The
autograd gradient drives the optimality-criteria loop of :func:`.problems.run_simp`
to the same five designs to 1.3e-13.  The dense assembly is the sparse one to 2.4e-16
of the largest entry at 2520 and 9840 free DOFs, the same bits on a repeated
assembly.  Cost with 8 threads: 0.37 s forward and 0.42 s per gradient at 2520 free
DOFs, 14 s and 15 s at 9840, where the sparse solve with the hand-written adjoint
takes 44 ms and 0.31 s.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch

from .density_filter import DensityFilter
from .fem2d import Q4Mesh
from .filter_chain import FilterChain, HeavisideProjection

__all__ = ["TorchSIMP"]


def _chain_operators(
    chain: FilterChain | DensityFilter | None, n_elems: int, dtype: torch.dtype,
) -> tuple[torch.Tensor | None, HeavisideProjection | None]:
    """The linear stage of ``chain`` as a dense matrix, and its projection."""
    if chain is None:
        return None, None
    if isinstance(chain, DensityFilter):
        return torch.from_numpy(np.asarray(chain.matrix.todense(), dtype=float)), None
    stages = list(chain.stages)
    projection = None
    if len(stages) == 2:
        if not isinstance(stages[1], HeavisideProjection):
            raise ValueError("TorchSIMP takes a linear filter and at most one HeavisideProjection")
        projection = stages[1]
    elif len(stages) != 1:
        raise ValueError("TorchSIMP takes a linear filter and at most one HeavisideProjection")
    if getattr(chain, "n_elems", n_elems) != n_elems:
        raise ValueError(f"the chain filters {chain.n_elems} densities, the mesh has {n_elems}")
    linear = stages[0]
    matrix = torch.empty(n_elems, n_elems, dtype=dtype)
    for j in range(n_elems):
        unit = np.zeros(n_elems)
        unit[j] = 1.0
        matrix[:, j] = torch.as_tensor(np.asarray(linear.apply(unit), dtype=float))
    return matrix, projection


class TorchSIMP:
    """The problem of :func:`.fem2d.compliance_and_displacements`, differentiable.

    ``mesh``, ``F`` and ``fixed`` are the arguments of that function; ``chain``
    is the regularisation applied to the design before the SIMP interpolation:
    ``None``, a :class:`.density_filter.DensityFilter`, or a
    :class:`.filter_chain.FilterChain` made of one linear filter and at most one
    :class:`.filter_chain.HeavisideProjection`.  All tensors are float64.

    Example, an objective without a hand-written adjoint::

        problem = TorchSIMP(mesh, F, fixed, chain=make_filter_chain("density+heaviside", nelx, nely))
        rho = torch.tensor(rho0, dtype=torch.float64, requires_grad=True)
        problem.displacements(rho)[tip_dof].backward()
        rho.grad
    """

    def __init__(self, mesh: Q4Mesh, F, fixed: Iterable[int], *, penal: float = 3.0,
                 E0: float = 1.0, Emin: float = 1e-9,
                 chain: FilterChain | DensityFilter | None = None) -> None:
        self.mesh = mesh
        self.penal = float(penal)
        self.E0 = float(E0)
        self.Emin = float(Emin)
        self.dtype = torch.float64

        load = np.asarray(F, dtype=float).ravel()
        if load.size != mesh.n_dof:
            raise ValueError(f"expected {mesh.n_dof} load entries, got {load.size}")
        self._load = torch.from_numpy(load)
        fixed = np.array(sorted({int(d) for d in fixed}), dtype=np.int64)
        self._free = torch.from_numpy(np.setdiff1d(np.arange(mesh.n_dof), fixed))
        self._load_free = self._load[self._free]

        # The scatter pattern of the assembly, reduced to the free DOFs: an
        # entry with a fixed row or column is dropped, the others are renumbered.
        dofs = mesh.element_dofs()
        rows = np.repeat(dofs, 8, axis=1).ravel()
        cols = np.tile(dofs, (1, 8)).ravel()
        number = np.full(mesh.n_dof, -1, dtype=np.int64)
        number[self._free.numpy()] = np.arange(self._free.numel())
        rows, cols = number[rows], number[cols]
        live = (rows >= 0) & (cols >= 0)
        self._rows = torch.from_numpy(rows[live])
        self._cols = torch.from_numpy(cols[live])
        self._live = torch.from_numpy(live)
        self._k0 = torch.from_numpy(np.ascontiguousarray(mesh.unit_stiffness(), dtype=float))

        self._filter, self._projection = _chain_operators(chain, mesh.n_elems, self.dtype)

    # -- the forward chain -------------------------------------------------
    def physical_densities(self, rho) -> torch.Tensor:
        """The densities the SIMP interpolation sees: filtered, then projected."""
        if torch.is_tensor(rho):
            x = rho.to(self.dtype).reshape(-1)
        else:
            x = torch.as_tensor(np.asarray(rho, dtype=float).ravel(), dtype=self.dtype)
        if x.numel() != self.mesh.n_elems:
            raise ValueError(f"expected {self.mesh.n_elems} densities, got {x.numel()}")
        if self._filter is not None:
            x = x @ self._filter.t()
        if self._projection is None:
            return x
        beta, eta = self._projection.beta, self._projection.eta
        scale = math.tanh(beta * eta) + math.tanh(beta * (1.0 - eta))
        return (math.tanh(beta * eta) + torch.tanh(beta * (x - eta))) / scale

    def moduli(self, rho_p: torch.Tensor) -> torch.Tensor:
        """SIMP interpolation ``Emin + rho_p**penal (E0 - Emin)``, element-wise."""
        return self.Emin + rho_p.pow(self.penal) * (self.E0 - self.Emin)

    def reduced_stiffness(self, E_elem: torch.Tensor) -> torch.Tensor:
        """Dense stiffness matrix of the free DOFs, ``(n_free, n_free)``."""
        n = self._free.numel()
        entries = (E_elem[:, None, None] * self._k0).reshape(-1)[self._live]
        return torch.zeros(n, n, dtype=self.dtype).index_put(
            (self._rows, self._cols), entries, accumulate=True,
        )

    def displacements(self, rho) -> torch.Tensor:
        """``u`` over all DOFs, zero on the fixed ones, as a function of ``rho``."""
        E = self.moduli(self.physical_densities(rho))
        u_free = torch.linalg.solve(self.reduced_stiffness(E), self._load_free)
        return torch.zeros(self.mesh.n_dof, dtype=self.dtype).scatter(0, self._free, u_free)

    def compliance(self, rho) -> torch.Tensor:
        """``C = F^T u``."""
        return self._load @ self.displacements(rho)
