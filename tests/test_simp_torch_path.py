# -*- coding: utf-8 -*-
"""The torch path of the SIMP problem against the gradients written by hand.

``simp/torch_path.py`` restates the problem of this package in torch, so that
the gradient of an objective on the displacement field comes from autograd
instead of from an adjoint derived for that objective.  The tests pin:

* the values are those of the SciPy path -- compliance, displacements, and the
  dense assembly against the sparse one -- for the five regularisations of
  :func:`make_filter_chain`;
* where a hand-written adjoint exists (the compliance, with and without filter
  and projection) the autograd gradient agrees with it to rounding;
* where none exists (the deflection of the unloaded bottom corner of the free
  end; the strain energy of one element) the autograd gradient agrees with an
  adjoint derived here for that objective from the SciPy-path functions, and
  with the central difference of the shared gradient kit
  (``tests/gradcheck_kit.py``), which also rejects the compliance gradient
  offered in the place of the first and the filtered gradient offered without
  the transpose of the filter;
* the autograd gradient drives the package's own optimality-criteria loop to
  the same designs as :func:`run_simp`.

Torch is an optional dependency of the package: without it the file is skipped.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gradcheck_kit import autograd_of, check_gradient, fd_sweep, format_sweep, rel_error  # noqa: E402
from tensorphysics.topology_optimization.simp import (  # noqa: E402
    DensityFilter,
    adjoint_sensitivity,
    adjoint_sensitivity_chain,
    assemble_stiffness,
    build_cantilever,
    compliance_and_displacements,
    filter_sensitivity,
    make_filter_chain,
)
from tensorphysics.topology_optimization.simp.fem2d import solve_dirichlet  # noqa: E402
from tensorphysics.topology_optimization.simp.problems import oc_update, run_simp  # noqa: E402
from tensorphysics.topology_optimization.simp.torch_path import TorchSIMP  # noqa: E402

RADIUS = 1.5
CHAINS = ("none", "density", "pde", "density+heaviside", "pde+heaviside")
PENAL, E0, EMIN = 3.0, 1.0, 1e-9


def _regularisation(kind, mesh):
    if kind == "none":
        return None
    if kind == "density":
        return DensityFilter(mesh.nelx, mesh.nely, RADIUS)
    return make_filter_chain(kind, mesh.nelx, mesh.nely, radius=RADIUS)


def _compliance_reference(kind, problem, rho):
    """Compliance, displacements and the hand-written compliance gradient."""
    mesh, F, fixed = problem.mesh, problem.F, problem.fixed_dofs
    reg = _regularisation(kind, mesh)
    physical = rho if reg is None else reg.apply(rho)
    C, u = compliance_and_displacements(mesh, physical, F, fixed)
    if reg is None or isinstance(reg, DensityFilter):
        _, _, dc = adjoint_sensitivity(mesh, rho, F, fixed, dens_filter=reg)
    else:
        _, _, dc = adjoint_sensitivity_chain(mesh, rho, F, fixed, reg)
    return C, u, dc


def _adjoint_written_here(kind, problem, rho, adjoint_load, direct=None):
    """``dJ/drho`` for ``J(u, E)`` from the SciPy-path functions.

    ``adjoint_load`` is ``dJ/du`` and ``direct`` is ``dJ/dE`` element-wise
    (``None`` when the objective does not touch the moduli directly):
    ``dJ/dE_e = direct_e - lam_e^T k0 u_e`` with ``K^T lam = dJ/du``, then the
    SIMP slope and the transpose of the regularisation.
    """
    mesh, F, fixed = problem.mesh, problem.F, problem.fixed_dofs
    reg = _regularisation(kind, mesh)
    physical = rho if reg is None else reg.apply(rho)
    E = EMIN + np.power(physical, PENAL) * (E0 - EMIN)
    K = assemble_stiffness(mesh, E)
    u = solve_dirichlet(K, F, fixed)
    lam = solve_dirichlet(K, adjoint_load, fixed)
    dofs, k0 = mesh.element_dofs(), mesh.unit_stiffness()
    dJ_dE = -np.einsum("ei,ij,ej->e", lam[dofs], k0, u[dofs])
    if direct is not None:
        dJ_dE = dJ_dE + direct
    dJ = dJ_dE * (PENAL * np.power(physical, PENAL - 1.0) * (E0 - EMIN))
    if reg is None:
        return dJ
    if isinstance(reg, DensityFilter):
        return filter_sensitivity(dJ, reg)
    return reg.apply_transpose(dJ)


@pytest.fixture(scope="module")
def problem():
    return build_cantilever(12, 6, 0.4)


@pytest.fixture(scope="module")
def design(problem):
    return 0.35 + 0.3 * np.random.default_rng(0).random(problem.n_elems)


# --------------------------------------------------------------------------
# values
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kind", CHAINS)
def test_values_and_compliance_gradient_match_the_scipy_path(problem, design, kind):
    mesh, F, fixed = problem.mesh, problem.F, problem.fixed_dofs
    model = TorchSIMP(mesh, F, fixed, chain=_regularisation(kind, mesh))
    rho = torch.tensor(design, dtype=torch.float64)
    C, u, dc = _compliance_reference(kind, problem, design)
    assert float(model.compliance(rho)) == pytest.approx(C, rel=1e-12)
    du = model.displacements(rho).detach().numpy() - u
    assert np.abs(du).max() < 1e-12 * np.abs(u).max()
    assert rel_error(autograd_of(model.compliance, rho), torch.tensor(dc)) < 1e-10


def test_dense_assembly_is_the_sparse_assembly():
    problem = build_cantilever(60, 20)
    mesh = problem.mesh
    model = TorchSIMP(mesh, problem.F, problem.fixed_dofs)
    E = torch.tensor(0.05 + 0.2 * np.random.default_rng(1).random(mesh.n_elems), dtype=torch.float64)
    K = model.reduced_stiffness(E)
    # 75 840 scatter entries: a second assembly must give the same bits
    assert torch.equal(K, model.reduced_stiffness(E))
    free = np.setdiff1d(np.arange(mesh.n_dof), np.array(problem.fixed_dofs))
    sparse = assemble_stiffness(mesh, E.numpy())[np.ix_(free, free)].toarray()
    assert np.abs(K.numpy() - sparse).max() < 1e-14 * np.abs(sparse).max()


# --------------------------------------------------------------------------
# the compliance: autograd against the kit, and the traps
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ("none", "density+heaviside"))
def test_compliance_gradient_clears_the_kit_sweep(problem, design, kind):
    mesh = problem.mesh
    model = TorchSIMP(mesh, problem.F, problem.fixed_dofs, chain=_regularisation(kind, mesh))
    sweep = check_gradient(model.compliance, torch.tensor(design, dtype=torch.float64), name=kind)
    print(f"\ncompliance, {kind}: autograd vs kit central difference {format_sweep(sweep)}")


def test_a_gradient_without_the_filter_transpose_does_not_pass(problem, design):
    mesh, F, fixed = problem.mesh, problem.F, problem.fixed_dofs
    dens = DensityFilter(mesh.nelx, mesh.nely, RADIUS)
    model = TorchSIMP(mesh, F, fixed, chain=dens)
    rho = torch.tensor(design, dtype=torch.float64)
    _, dc_physical, _ = adjoint_sensitivity(mesh, design, F, fixed, dens_filter=dens)
    sweep = fd_sweep(model.compliance, rho, torch.tensor(dc_physical), steps=(1e-3, 1e-4, 1e-5))
    print(f"\ndC/drho_tilde offered as dC/drho: {format_sweep(sweep)}")
    assert min(sweep.values()) > 1e-6


def test_a_float32_design_is_refused(problem):
    model = TorchSIMP(problem.mesh, problem.F, problem.fixed_dofs)
    with pytest.raises(AssertionError, match="float64"):
        check_gradient(model.compliance, torch.full((problem.n_elems,), 0.5, dtype=torch.float32))


def test_a_singular_design_raises(problem):
    mesh, F, fixed = problem.mesh, problem.F, problem.fixed_dofs
    model = TorchSIMP(mesh, F, fixed, Emin=0.0)
    with pytest.raises(torch.linalg.LinAlgError):
        model.displacements(torch.zeros(problem.n_elems, dtype=torch.float64))


# --------------------------------------------------------------------------
# objectives without a hand-written adjoint
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def corner(problem):
    """The unloaded bottom corner node of the free end, vertical DOF."""
    return problem.mesh.node_dofs(problem.mesh.nelx, 0)[1]


@pytest.fixture(scope="module")
def element(problem):
    """An element on the clamped edge, where the strain energy is largest."""
    return 0


def _corner_load(problem, dof):
    load = np.zeros(problem.mesh.n_dof)
    load[dof] = 1.0
    return load


def _element_energy(model, mesh, element):
    """Strain energy of one element: a function of ``u`` and of its own modulus."""
    dofs = torch.from_numpy(mesh.element_dofs()[element])
    k0 = torch.from_numpy(mesh.unit_stiffness())

    def objective(rho):
        u_e = model.displacements(rho)[dofs]
        return model.moduli(model.physical_densities(rho))[element] * (u_e @ k0 @ u_e)

    return objective


@pytest.mark.parametrize("kind", CHAINS)
def test_corner_deflection_gradient_matches_an_adjoint_written_for_it(problem, design, corner, kind):
    mesh = problem.mesh
    model = TorchSIMP(mesh, problem.F, problem.fixed_dofs, chain=_regularisation(kind, mesh))
    rho = torch.tensor(design, dtype=torch.float64)
    ad = autograd_of(lambda r: model.displacements(r)[corner], rho)
    own = _adjoint_written_here(kind, problem, design, _corner_load(problem, corner))
    _, _, dc = _compliance_reference(kind, problem, design)
    assert rel_error(ad, torch.tensor(own)) < 1e-10
    # the compliance adjoint is the response to the real load, not to a unit
    # load at the measured DOF: it is not this gradient
    assert rel_error(torch.tensor(own), torch.tensor(dc)) > 1e-2


def test_corner_deflection_gradient_clears_the_kit_sweep(problem, design, corner):
    mesh = problem.mesh
    model = TorchSIMP(mesh, problem.F, problem.fixed_dofs,
                      chain=make_filter_chain("density+heaviside", mesh.nelx, mesh.nely, radius=RADIUS))
    rho = torch.tensor(design, dtype=torch.float64)

    def objective(r):
        return model.displacements(r)[corner]

    sweep = check_gradient(objective, rho, name="corner deflection")
    print(f"\ncorner deflection, density+heaviside: autograd vs kit central difference {format_sweep(sweep)}")
    _, _, dc = _compliance_reference("density+heaviside", problem, design)
    offered = fd_sweep(objective, rho, torch.tensor(dc), steps=(1e-3, 1e-4, 1e-5))
    print(f"compliance gradient offered in its place: {format_sweep(offered)}")
    assert min(offered.values()) > 1e-6


def test_element_strain_energy_gradient(problem, design, element):
    mesh, F, fixed = problem.mesh, problem.F, problem.fixed_dofs
    model = TorchSIMP(mesh, F, fixed)
    rho = torch.tensor(design, dtype=torch.float64)
    objective = _element_energy(model, mesh, element)

    def reference():
        E = EMIN + np.power(design, PENAL) * (E0 - EMIN)
        K = assemble_stiffness(mesh, E)
        u = solve_dirichlet(K, F, fixed)
        dofs, k0 = mesh.element_dofs(), mesh.unit_stiffness()
        load = np.zeros(mesh.n_dof)
        load[dofs[element]] = 2.0 * E[element] * (k0 @ u[dofs[element]])
        direct = np.zeros(mesh.n_elems)
        direct[element] = u[dofs[element]] @ k0 @ u[dofs[element]]
        return _adjoint_written_here("none", problem, design, load, direct)

    ad = autograd_of(objective, rho)
    assert rel_error(ad, torch.tensor(reference())) < 1e-10
    sweep = check_gradient(objective, rho, name="element strain energy")
    print(f"\nelement strain energy: autograd vs kit central difference {format_sweep(sweep)}")


# --------------------------------------------------------------------------
# the gradient in the optimiser
# --------------------------------------------------------------------------
def test_autograd_gradient_drives_the_oc_loop_like_run_simp(problem):
    mesh = problem.mesh
    dens = DensityFilter(mesh.nelx, mesh.nely, RADIUS)
    model = TorchSIMP(mesh, problem.F, problem.fixed_dofs, chain=dens)
    dv = dens.matrix.T @ np.ones(problem.n_elems) / problem.n_elems
    rho = np.full(problem.n_elems, problem.volfrac)
    for _ in range(5):
        leaf = torch.tensor(rho, dtype=torch.float64, requires_grad=True)
        (grad,) = torch.autograd.grad(model.compliance(leaf), leaf)
        rho = oc_update(rho, grad.numpy(), dv, problem.volfrac)
    reference = run_simp(problem, radius=RADIUS, iters=5)
    assert reference["iterations"] == 5
    assert np.abs(reference["rho"] - problem.volfrac).max() > 1e-3
    assert reference["compliance"] < reference["history"][0]["compliance"]
    assert np.abs(rho - reference["rho"]).max() < 1e-10


def test_torch_path_is_exported_without_importing_torch():
    """``TorchSIMP`` is public, and torch stays an optional dependency."""
    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    script = (
        "import sys; import tensorphysics.topology_optimization.simp as simp; "
        "assert 'torch' not in sys.modules, 'torch imported by the package'; "
        "assert simp.TorchSIMP.__name__ == 'TorchSIMP'; "
        "assert 'torch' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "PYTHONPATH": str(src)})
