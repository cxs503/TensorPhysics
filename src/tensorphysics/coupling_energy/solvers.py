"""Compact reference field solvers for the coupling-energy contract harness.

TensorPhysics owns cross-solver coordination and verification, not solver
kernels; these are the *minimum* executables needed to produce a real interface
flux/force with a real discretisation, so that conservation statements are made
about actual numerical objects instead of about bookkeeping identities:

* :class:`ThermalLBM2D` — D2Q9 advection-diffusion LBM for a passive scalar
  (constant velocity field, u = 0 by default).  Collision is BGK; walls are
  conservative full-way bounce-back except the coupled (south) face, which is a
  Dirichlet wall implemented as anti-bounce-back.  The scalar injected by that
  wall is returned step by step, which makes the interface flux an *exactly*
  measured quantity rather than a modelling assumption.
* :class:`Q4ThermalFEM` — 4-node bilinear quadrilateral transient heat
  conduction with a lumped capacity matrix.  Lumping is what makes the discrete
  energy balance coordinate-wise exact: ``E = sum_i M_i T_i`` changes only by
  the boundary flux terms.
* :class:`Q4PlaneStressFEM` — the same mesh, plane-stress elasticity, explicit
  central-difference (velocity-Verlet) integration with a lumped mass matrix.
* :class:`DEM2D` — rigid circular particles with linear spring-dashpot contact
  against a deforming boundary; the contact force is a single scalar per contact
  which the caller books into both sides (shared force).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = [
    "NumpyDEM2D",
    "ThermalLBM2D",
    "Q4Mesh",
    "Q4ThermalFEM",
    "Q4PlaneStressFEM",
    "DEM2D",
    "ContactLaw",
]

# ---------------------------------------------------------------------------
# D2Q9 lattice
# ---------------------------------------------------------------------------
_W = np.array([4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4)
_EX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
_EY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
_OPP = np.array([0, 3, 4, 1, 2, 6, 5, 8, 7])
#: lattice sound speed squared for D2Q9.
CS2 = 1.0 / 3.0


class ThermalLBM2D:
    """D2Q9 passive-scalar (temperature) LBM on an ``ny x nx`` lattice.

    Parameters
    ----------
    tau:
        BGK relaxation time; the lattice diffusivity is ``(tau - 0.5) / 3``.
    u:
        Optional constant advection velocity (lattice units).  ``u=0`` keeps the
        total scalar exactly conserved by collision and streaming, which is the
        regime used for the strict energy-conservation gates.
    """

    def __init__(self, nx: int, ny: int, tau: float = 1.0, T_init: float = 0.0,
                 u: tuple[float, float] = (0.0, 0.0)) -> None:
        if nx < 3 or ny < 3:
            raise ValueError("lattice must be at least 3x3")
        if tau <= 0.5:
            raise ValueError("tau must exceed 0.5 for a positive diffusivity")
        self.nx, self.ny = int(nx), int(ny)
        self.tau = float(tau)
        self.u = (float(u[0]), float(u[1]))
        self.f = np.zeros((9, self.ny, self.nx))
        self.f[:] = _W[:, None, None] * float(T_init)
        self._iy, self._ix = np.meshgrid(np.arange(self.ny), np.arange(self.nx),
                                         indexing="ij")
        # Streaming map (static geometry) is built once: push destinations and
        # bounce-back sources per direction.  Without this the wall treatment
        # costs a pair of fancy-index operations per direction and step.
        self._map = None

    # -- observables -----------------------------------------------------------
    @property
    def diffusivity(self) -> float:
        """Lattice thermal diffusivity of the BGK collision model."""
        return CS2 * (self.tau - 0.5)

    @property
    def T(self) -> np.ndarray:
        return self.f.sum(axis=0)

    def total(self) -> float:
        return float(self.f.sum())

    def south_wall_temperature(self) -> np.ndarray:
        return self.T[0, :].copy()

    def nonequilibrium_wall_flux(self) -> np.ndarray:
        """Per-column interface flux from the non-equilibrium populations.

        For the advection-diffusion LBM the wall-normal flux is
        ``q_y = -sum_i e_iy (f_i - f_i^eq) / tau`` in lattice units.  This is the
        *independently estimated* flux (the 'order 0' side of the consistency
        check): it is not the value handed to the solid.
        """
        T = self.T
        feq = _W[:, None, None] * T[None, :, :]
        fneq = self.f - feq
        return -np.tensordot(_EY, fneq[:, 0, :], axes=(0, 0)) / self.tau

    def _streaming_map(self):
        if self._map is None:
            maps = []
            for i in range(9):
                dest_x = self._ix + _EX[i]
                dest_y = self._iy + _EY[i]
                inside = (dest_x >= 0) & (dest_x < self.nx) & (dest_y >= 0) & (dest_y < self.ny)
                iy, ix = inside.nonzero()
                dy = dest_y[inside]
                dx = dest_x[inside]
                oy, ox = (~inside).nonzero()
                maps.append(((iy, ix, dy, dx), (oy, ox)))
            self._map = maps
        return self._map

    # -- time step -------------------------------------------------------------
    def step(self, wall_T: Sequence[float] | None = None) -> float:
        """Advance one lattice step, returning the scalar injected at the wall.

        Positive return value means the south (coupled) wall *feeds* the fluid;
        the sign convention is the one used by the caller to book the exchange.
        """
        f = self.f
        T = f.sum(axis=0)
        feq = _W[:, None, None] * T[None, :, :]
        if self.u[0] != 0.0 or self.u[1] != 0.0:
            ux, uy = self.u
            cu = _EX[:, None, None] * ux + _EY[:, None, None] * uy
            feq = feq * (1.0 + 3.0 * cu)
        fpost = f + (feq - f) / self.tau

        g = np.zeros_like(f)
        bounce = np.zeros_like(f)
        # --- push streaming with half-way bounce-back -----------------------
        # Every population is pushed to its destination node; if that node lies
        # outside the domain the wall sits half-way between source and
        # destination and the population is reflected into the opposite
        # direction *at the source node*.  Each value therefore lands exactly
        # once, which makes the step conservative by construction.  Two defects
        # of the original pull implementation are removed here:
        #   * bounce-back targets were accumulated into ``g`` before later
        #     direction assignments overwrote them (one reflected population
        #     destroyed per wall node and step);
        #   * the population reflected was the incoming one instead of the
        #     outgoing one, so a non-uniform field leaked at the walls.
        # i = 0 (rest direction) is streamed too: it stays on its own node.
        for i, (push, bnc) in enumerate(self._streaming_map()):
            iy, ix, dy, dx = push
            if iy.size:
                g[i][dy, dx] = fpost[i][iy, ix]
            oy, ox = bnc
            if oy.size:
                bounce[_OPP[i]][oy, ox] += fpost[i][oy, ox]
        g = g + bounce

        injected = 0.0
        if wall_T is not None:
            Tw = np.asarray(wall_T, dtype=float).reshape(-1)
            if Tw.size != self.nx:
                raise ValueError("wall_T must provide one value per lattice column")
            # anti-bounce-back Dirichlet wall: the incoming population becomes
            # -f_out + 2 w_i T_w instead of the reflected f_out
            # directions whose *source* lies below the south row (ey = +1):
            # these are the populations that would enter the domain through the
            # wall, and they are replaced by the anti-bounce-back value
            for i in (2, 5, 6):
                old = fpost[_OPP[i]][0, :]
                new = -old + 2.0 * _W[i] * Tw
                g[i][0, :] += new - old
                injected += float((new - old).sum())
        self.f = g
        return injected


# ---------------------------------------------------------------------------
# 2D quadrilateral finite elements
# ---------------------------------------------------------------------------
_G = np.array([-1.0, 1.0]) / math.sqrt(3.0)


def _q4_shape(xi: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                         (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                          [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
    return N, dN


class Q4Mesh:
    """Structured bilinear quad mesh on ``[0, lx] x [0, ly]``."""

    def __init__(self, nx: int, ny: int, lx: float, ly: float) -> None:
        if nx < 1 or ny < 1:
            raise ValueError("mesh needs at least one cell per direction")
        self.nx, self.ny = int(nx), int(ny)
        self.lx, self.ly = float(lx), float(ly)
        xs = np.linspace(0.0, self.lx, self.nx + 1)
        ys = np.linspace(0.0, self.ly, self.ny + 1)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.nodes = np.column_stack([X.ravel(order="C"), Y.ravel(order="C")])
        quads = []
        for i in range(self.nx):
            for j in range(self.ny):
                quads.append([self.node(i, j), self.node(i + 1, j),
                              self.node(i + 1, j + 1), self.node(i, j + 1)])
        self.quads = np.array(quads, dtype=int)

    def node(self, i: int, j: int) -> int:
        return i * (self.ny + 1) + j

    def row(self, j: int) -> np.ndarray:
        return np.array([self.node(i, j) for i in range(self.nx + 1)], dtype=int)

    def column(self, i: int) -> np.ndarray:
        return np.array([self.node(i, j) for j in range(self.ny + 1)], dtype=int)

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    def element_area(self) -> float:
        return (self.lx / self.nx) * (self.ly / self.ny)

    def _gradients(self, coords: np.ndarray):
        grads, dets = [], []
        for xi in _G:
            for eta in _G:
                _, dN = _q4_shape(xi, eta)
                J = dN @ coords
                detJ = float(np.linalg.det(J))
                if detJ <= 0.0:
                    raise ValueError("inverted quadrilateral element")
                grads.append(np.linalg.solve(J, dN))
                dets.append(detJ)
        return grads, dets

    def gradients(self):
        """Yield ``(element_nodes, [dNdx_gp], [detJ_gp])`` for every element."""
        for quad in self.quads:
            grads, dets = self._gradients(self.nodes[quad])
            yield quad, grads, dets


class Q4ThermalFEM:
    """Transient heat conduction with lumped capacity (backward Euler).

    Discrete energy ``E = sum_i M_i T_i`` [J] changes exactly by ``dt * sum b``
    per step for insulated boundaries, which is the property the ledger relies
    on.
    """

    def __init__(self, mesh: Q4Mesh, conductivity: float, volumetric_heat_capacity: float,
                 thickness: float = 1.0, T_init: float = 0.0) -> None:
        self.mesh = mesh
        self.k = float(conductivity)
        self.rhoc = float(volumetric_heat_capacity)
        self.thickness = float(thickness)
        n = mesh.n_nodes
        K = np.zeros((n, n))
        for quad, grads, dets in mesh.gradients():
            ke = np.zeros((4, 4))
            for dNdx, detJ in zip(grads, dets):
                ke += self.k * self.thickness * (dNdx.T @ dNdx) * detJ
            for a in range(4):
                for b in range(4):
                    K[quad[a], quad[b]] += ke[a, b]
        area4 = mesh.element_area() / 4.0
        M = np.zeros(n)
        for quad in mesh.quads:
            M[quad] += self.rhoc * self.thickness * area4
        self.K = K
        self.M = M
        self.T = np.full(n, float(T_init))

    def energy(self) -> float:
        return float(np.dot(self.M, self.T))

    def step(self, dt: float, flux: np.ndarray | None = None,
             matrix_inverse: np.ndarray | None = None) -> None:
        """One backward-Euler step with an optional nodal Neumann heat rate [W]."""
        A = np.diag(self.M / dt) + self.K
        rhs = (self.M / dt) * self.T
        if flux is not None:
            rhs = rhs + np.asarray(flux, dtype=float)
        inv = np.linalg.inv(A) if matrix_inverse is None else matrix_inverse
        self.T = inv @ rhs

    def cached_inverse(self, dt: float) -> np.ndarray:
        return np.linalg.inv(np.diag(self.M / dt) + self.K)

    def interface_flux_estimate(self, row: np.ndarray, spacing: float,
                                band: float) -> np.ndarray:
        """One-sided Fourier flux ``-k dT/dy`` at the top row [W per node]."""
        below = self.mesh.row(1)
        grad = (self.T[row] - self.T[below]) / band
        return -self.k * grad * spacing * self.thickness


class Q4PlaneStressFEM:
    """Plane-stress elasticity with explicit velocity-Verlet integration."""

    def __init__(self, mesh: Q4Mesh, young: float, poisson: float, density: float,
                 thickness: float = 1.0) -> None:
        self.mesh = mesh
        self.E = float(young)
        self.nu = float(poisson)
        self.rho = float(density)
        self.thickness = float(thickness)
        n = mesh.n_nodes
        K = np.zeros((2 * n, 2 * n))
        D = (self.E / (1.0 - self.nu ** 2)) * np.array(
            [[1.0, self.nu, 0.0], [self.nu, 1.0, 0.0],
             [0.0, 0.0, (1.0 - self.nu) / 2.0]])
        for quad, grads, dets in mesh.gradients():
            ke = np.zeros((8, 8))
            for dNdx, detJ in zip(grads, dets):
                B = np.zeros((3, 8))
                for a in range(4):
                    B[0, 2 * a] = dNdx[0, a]
                    B[1, 2 * a + 1] = dNdx[1, a]
                    B[2, 2 * a] = dNdx[1, a]
                    B[2, 2 * a + 1] = dNdx[0, a]
                ke += self.thickness * detJ * (B.T @ D @ B)
            dofs = np.array([[2 * q, 2 * q + 1] for q in quad]).ravel()
            K[np.ix_(dofs, dofs)] += ke
        area4 = mesh.element_area() / 4.0
        m = np.zeros(n)
        for quad in mesh.quads:
            m[quad] += self.rho * self.thickness * area4
        self.K = K
        self.mass = np.repeat(m, 2)
        self.u = np.zeros(2 * n)
        self.v = np.zeros(2 * n)
        self.fixed = np.zeros(2 * n, dtype=bool)

    def fix(self, nodes: Sequence[int]) -> None:
        for node in nodes:
            self.fixed[2 * node] = True
            self.fixed[2 * node + 1] = True

    def critical_dt(self, safety: float = 0.5) -> float:
        omega2 = np.linalg.eigvalsh(np.linalg.pinv(np.diag(self.mass)) @ self.K).max()
        return safety * 2.0 / math.sqrt(max(float(omega2), 1e-300))

    def strain_energy(self) -> float:
        return 0.5 * float(self.u @ (self.K @ self.u))

    def kinetic_energy(self) -> float:
        return 0.5 * float(np.dot(self.mass, self.v ** 2))

    def energy(self) -> float:
        return self.strain_energy() + self.kinetic_energy()

    def accelerations(self, f_ext: np.ndarray | None = None) -> np.ndarray:
        f = -(self.K @ self.u)
        if f_ext is not None:
            f = f + np.asarray(f_ext, dtype=float)
        f[self.fixed] = 0.0
        return f / self.mass

    def step(self, dt: float, f_ext: np.ndarray | None = None) -> None:
        """Velocity-Verlet (symplectic) step with an external nodal force [N]."""
        a0 = self.accelerations(f_ext)
        self.u = self.u + dt * self.v + 0.5 * dt * dt * a0
        a1 = self.accelerations(f_ext)
        self.v = self.v + 0.5 * dt * (a0 + a1)
        self.u[self.fixed] = 0.0
        self.v[self.fixed] = 0.0


# ---------------------------------------------------------------------------
# DEM
# ---------------------------------------------------------------------------
@dataclass
class ContactLaw:
    """Linear spring-dashpot contact law (Hertzian reduction for small overlap)."""

    stiffness: float = 2.0e7
    damping: float = 0.0

    def force(self, overlap: float, overlap_rate: float) -> float:
        if overlap <= 0.0:
            return 0.0
        return self.stiffness * overlap + self.damping * max(overlap_rate, 0.0)

    def potential(self, overlap: float) -> float:
        if overlap <= 0.0:
            return 0.0
        return 0.5 * self.stiffness * overlap * overlap


class DEM2D:
    """Rigid circular particles interacting with a moving wall (``x = x_wall(y)``).

    The particles are integrated with velocity-Verlet.  Contact against the
    plate's right edge uses the *nearest plate node* for the wall velocity and
    position, which keeps the force sharing exactly one scalar per contact.
    """

    def __init__(self, positions: np.ndarray, velocities: np.ndarray, radii: np.ndarray,
                 density: float, thickness: float = 1.0,
                 law: ContactLaw | None = None) -> None:
        self.pos = np.asarray(positions, dtype=float).copy()
        self.vel = np.asarray(velocities, dtype=float).copy()
        self.radius = np.asarray(radii, dtype=float).copy()
        if not (self.pos.shape[0] == self.vel.shape[0] == self.radius.shape[0]):
            raise ValueError("positions, velocities and radii must agree")
        self.area = math.pi * self.radius ** 2
        self.mass = density * thickness * self.area
        self.law = law or ContactLaw()

    @property
    def kinetic_energy(self) -> float:
        return float(0.5 * np.dot(self.mass, np.sum(self.vel ** 2, axis=1)))

    def momentum(self) -> np.ndarray:
        return np.sum(self.mass[:, None] * self.vel, axis=0)

    def contact_forces(self, wall_x: np.ndarray, wall_vel: np.ndarray,
                       wall_y: np.ndarray, node_of: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(force_on_particles, force_per_wall_node, overlaps, node_ids)``.

        Contact is one-sided along ``-x``: the particle approaches the plate's
        right edge located at ``wall_x[node_of]``.  Overlap is
        ``r - (x_p - x_wall)``; the overlap rate is ``-(v_px - v_wall_x)``.
        """
        gaps = self.pos[:, 0] - wall_x[node_of] - self.radius
        overlaps = np.maximum(-gaps, 0.0)
        rates = -(self.vel[:, 0] - wall_vel[node_of])
        mags = np.array([self.law.force(o, r) for o, r in zip(overlaps, rates)])
        # compression pushes the two bodies apart: the particle (which sits at
        # x_p > x_wall) is pushed towards +x, the wall towards -x.  The two
        # forces are equal and opposite, which is what makes the exchange
        # momentum-conserving.
        f_particles = np.column_stack([mags, np.zeros_like(mags)])
        f_nodes = np.zeros((wall_x.size, 2))
        np.add.at(f_nodes, node_of, np.column_stack([-mags, np.zeros_like(mags)]))
        return f_particles, f_nodes, overlaps, node_of

    def step(self, dt: float, force: np.ndarray) -> None:
        acc = force / self.mass[:, None]
        # velocity-Verlet: positions updated with the current acceleration,
        # the caller re-evaluates the contact force for the half-kick.
        self.pos = self.pos + dt * self.vel + 0.5 * dt * dt * acc
        self.vel = self.vel + dt * acc

# ---------------------------------------------------------------------------
# Numpy-based DEM (torch-free backend for AC5/AC6)
# ---------------------------------------------------------------------------
class NumpyDEM2D:
    """Pure-numpy 2D DEM solver for coupling-chain maturation (AC5/AC6).

    This is a numpy-only implementation of the DEM kernel, designed to run
    in a clean venv without torch.  It provides:
    - Bit-level reproducibility with a fixed seed
    - Energy and momentum bookkeeping
    - Interface for coupling with LBM/FEM solvers

    The physics is identical to :class:`DEM2D` but the implementation uses
    only numpy, making it suitable for the torch-free acceptance tests.
    """

    def __init__(self, n_particles: int, seed: int = 42,
                 domain: tuple[float, float] = (1.0, 1.0),
                 radius: float = 0.02, density: float = 1000.0,
                 stiffness: float = 1.0e7, damping: float = 100.0,
                 gravity: float = 0.0) -> None:
        """Initialize a random packing of circular particles.

        Parameters
        ----------
        n_particles:
            Number of particles to create.
        seed:
            Random seed for reproducible initial conditions.
        domain:
            (width, height) of the simulation domain.
        radius:
            Particle radius (uniform size).
        density:
            Particle material density [kg/m^3].
        stiffness:
            Contact stiffness [N/m].
        damping:
            Contact damping coefficient [N*s/m].
        gravity:
            Gravitational acceleration [m/s^2] (positive = downward).
        """
        self.n = int(n_particles)
        self.domain = (float(domain[0]), float(domain[1]))
        self.radius = float(radius)
        self.density = float(density)
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.gravity = float(gravity)

        rng = np.random.RandomState(seed)
        # Random initial positions (avoiding overlaps)
        self.pos = np.zeros((self.n, 2))
        self.vel = np.zeros((self.n, 2))
        self.mass = np.full(self.n, density * np.pi * radius ** 2)

        # Place particles with simple rejection sampling
        max_attempts = 1000
        for i in range(self.n):
            placed = False
            for _ in range(max_attempts):
                x = rng.uniform(radius, domain[0] - radius)
                y = rng.uniform(radius, domain[1] - radius)
                candidate = np.array([x, y])
                # Check overlap with existing particles
                if i == 0:
                    self.pos[i] = candidate
                    placed = True
                    break
                dists = np.linalg.norm(self.pos[:i] - candidate, axis=1)
                if np.all(dists >= 2.0 * radius):
                    self.pos[i] = candidate
                    placed = True
                    break
            if not placed:
                # Fallback: place anywhere (may overlap initially)
                self.pos[i] = np.array([
                    rng.uniform(radius, domain[0] - radius),
                    rng.uniform(radius, domain[1] - radius)
                ])

        # Small random initial velocities
        self.vel = rng.uniform(-0.1, 0.1, (self.n, 2))

        # Bookkeeping
        self.time = 0.0
        self.step_count = 0
        self.kinetic_energy_history: list[float] = []
        self.potential_energy_history: list[float] = []
        self.total_energy_history: list[float] = []
        self.dissipated_energy = 0.0
        self._last_damping_power = 0.0

    @property
    def kinetic_energy(self) -> float:
        return float(0.5 * np.sum(self.mass[:, None] * self.vel ** 2))

    @property
    def potential_energy(self) -> float:
        """Elastic potential energy from contacts."""
        e_pot = 0.0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                dist = np.linalg.norm(self.pos[i] - self.pos[j])
                overlap = 2.0 * self.radius - dist
                if overlap > 0.0:
                    e_pot += 0.5 * self.stiffness * overlap ** 2
        # Wall contacts
        for i in range(self.n):
            for dim in range(2):
                if self.pos[i, dim] < self.radius:
                    overlap = self.radius - self.pos[i, dim]
                    e_pot += 0.5 * self.stiffness * overlap ** 2
                if self.pos[i, dim] > self.domain[dim] - self.radius:
                    overlap = self.pos[i, dim] - (self.domain[dim] - self.radius)
                    e_pot += 0.5 * self.stiffness * overlap ** 2
        return e_pot

    @property
    def total_energy(self) -> float:
        return self.kinetic_energy + self.potential_energy

    def momentum(self) -> np.ndarray:
        return np.sum(self.mass[:, None] * self.vel, axis=0)

    def _compute_forces(self) -> np.ndarray:
        """Compute all forces on particles (contacts + gravity + walls)."""
        forces = np.zeros((self.n, 2))
        damping_power = 0.0

        # Gravity
        forces[:, 1] -= self.mass * self.gravity

        # Particle-particle contacts
        for i in range(self.n):
            for j in range(i + 1, self.n):
                diff = self.pos[j] - self.pos[i]
                dist = np.linalg.norm(diff)
                if dist < 2.0 * self.radius and dist > 1e-15:
                    overlap = 2.0 * self.radius - dist
                    normal = diff / dist
                    rel_vel = self.vel[j] - self.vel[i]
                    # normal points from i to j; distance rate is positive
                    # on separation, while compression rate has the opposite sign.
                    compression_rate = -np.dot(rel_vel, normal)
                    damping_rate = max(compression_rate, 0.0)
                    damping_power += self.damping * damping_rate ** 2
                    f_mag = self.stiffness * overlap + self.damping * damping_rate
                    f_vec = f_mag * normal
                    forces[i] -= f_vec
                    forces[j] += f_vec

        # Wall contacts
        for i in range(self.n):
            for dim in range(2):
                if self.pos[i, dim] < self.radius:
                    overlap = self.radius - self.pos[i, dim]
                    rate = -self.vel[i, dim]
                    damping_rate = max(rate, 0.0)
                    damping_power += self.damping * damping_rate ** 2
                    f = self.stiffness * overlap + self.damping * damping_rate
                    forces[i, dim] += f
                elif self.pos[i, dim] > self.domain[dim] - self.radius:
                    overlap = self.pos[i, dim] - (self.domain[dim] - self.radius)
                    rate = self.vel[i, dim]
                    damping_rate = max(rate, 0.0)
                    damping_power += self.damping * damping_rate ** 2
                    f = self.stiffness * overlap + self.damping * damping_rate
                    forces[i, dim] -= f

        self._last_damping_power = damping_power
        return forces

    def step(self, dt: float) -> dict:
        """Velocity-Verlet integration step.

        Returns a dict with energy and momentum bookkeeping info.
        """
        dt = float(dt)
        forces = self._compute_forces()
        power_start = self._last_damping_power
        acc = forces / self.mass[:, None]

        # Position update
        self.pos = self.pos + dt * self.vel + 0.5 * dt * dt * acc

        # Force re-evaluation at new positions
        forces_new = self._compute_forces()
        power_end = self._last_damping_power
        acc_new = forces_new / self.mass[:, None]
        self.dissipated_energy += 0.5 * dt * (power_start + power_end)

        # Velocity update
        self.vel = self.vel + 0.5 * dt * (acc + acc_new)

        self.time += dt
        self.step_count += 1

        # Bookkeeping
        ke = self.kinetic_energy
        pe = self.potential_energy
        self.kinetic_energy_history.append(ke)
        self.potential_energy_history.append(pe)
        self.total_energy_history.append(ke + pe)

        return {
            "time": self.time,
            "step": self.step_count,
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": ke + pe,
            "momentum": self.momentum().tolist(),
        }

    def state_dict(self) -> dict:
        """Return a serializable state dict for reproducibility checks."""
        return {
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "time": self.time,
            "step_count": self.step_count,
            "dissipated_energy": self.dissipated_energy,
        }

    def load_state(self, state: dict) -> None:
        """Load state from a dict (for reproducibility verification)."""
        self.pos = np.array(state["pos"], dtype=float).copy()
        self.vel = np.array(state["vel"], dtype=float).copy()
        self.time = float(state["time"])
        self.step_count = int(state["step_count"])
        self.dissipated_energy = float(state.get("dissipated_energy", 0.0))

    def settling_energy_drift(self, n_steps: int, dt: float) -> float:
        """Run a settling scenario and return the relative energy drift.

        This is the AC8 test: 10^5 step energy drift < 1%.
        """
        # Contact damping is non-conservative.  Audit the full mechanical
        # energy budget (mechanical + dissipated), not mechanical energy alone.
        e0 = self.total_energy + self.dissipated_energy
        for _ in range(n_steps):
            self.step(dt)
        e_final = self.total_energy + self.dissipated_energy
        if abs(e0) < 1e-300:
            return 0.0
        return abs(e_final - e0) / abs(e0)
