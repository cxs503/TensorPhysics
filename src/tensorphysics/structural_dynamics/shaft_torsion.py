"""
Propulsion Shaft Torsional Vibration Analysis
==============================================
Ice milling torque pulse → torsional vibration response & safety margin.

Analytical anchor
-----------------
Uniform shaft (fixed–free):  f_n = (2n-1)·√(G/ρ) / (4L),  n = 1,…

Lumped model
------------
N-element chain:  propeller – shaft segments – gear – motor
Matrix eigenvalue + Holzer table cross-check.

Transient
---------
Newmark-β (average acceleration, γ=½, β=¼) with ice-milling torque
(BPF + phase jitter).

Outputs
-------
TAF (Torque Amplification Factor), shaft segment shear stress amplitude,
comparison with IACS ice-class torsional vibration limits.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Tuple, Dict, Any
from scipy import sparse
from scipy.sparse.linalg import spsolve, splu


# ─────────────────────────────────────────────────────────────
# 1. Analytical uniform-shaft modal solution
# ─────────────────────────────────────────────────────────────

@dataclass
class UniformShaftAnalytical:
    """Closed-form natural frequencies for a uniform shaft (fixed–free).

    f_n = (2n-1) * c / (4L),   c = √(G/ρ)
    """
    G: float       # Shear modulus [Pa]
    rho: float     # Density [kg/m³]
    L: float       # Shaft length [m]
    J: float = 0.006136  # Polar moment of area [m⁴] (default ~500 mm dia.)

    @property
    def c(self) -> float:
        """Torsional wave speed [m/s]."""
        return np.sqrt(self.G / self.rho)

    def frequency(self, n: int) -> float:
        """Natural frequency of mode n (1-indexed) [Hz]."""
        return (2 * n - 1) * self.c / (4.0 * self.L)

    def frequencies(self, n_modes: int) -> np.ndarray:
        """First *n_modes* natural frequencies [Hz]."""
        ns = np.arange(1, n_modes + 1)
        return (2 * ns - 1) * self.c / (4.0 * self.L)

    def omega(self, n: int) -> float:
        """Circular natural frequency [rad/s]."""
        return 2.0 * np.pi * self.frequency(n)


# ─────────────────────────────────────────────────────────────
# 2. Lumped inertia–torsional spring chain
# ─────────────────────────────────────────────────────────────

@dataclass
class LumpedInertia:
    """A single lumped inertia node."""
    name: str
    J: float       # Mass moment of inertia [kg·m²]
    location: float  # Axial position [m]


@dataclass
class TorsionalSpring:
    """A torsional spring (shaft segment or coupling)."""
    name: str
    k: float       # Torsional stiffness [N·m/rad]
    left_node: int
    right_node: int


class LumpedMassSpringModel:
    """Build M, K matrices for a lumped inertia–spring chain.

    Nodes are ordered 0 … n_nodes-1.
    Boundary: node 0 is typically the engine/gearbox (may be fixed or free).
    """

    def __init__(self):
        self.inertias: List[LumpedInertia] = []
        self.springs: List[TorsionalSpring] = []
        self.fixed_nodes: List[int] = []

    def add_inertia(self, name: str, J: float, location: float) -> int:
        idx = len(self.inertias)
        self.inertias.append(LumpedInertia(name, J, location))
        return idx

    def add_spring(self, name: str, k: float, left: int, right: int):
        self.springs.append(TorsionalSpring(name, k, left, right))

    def fix_node(self, node: int):
        self.fixed_nodes.append(node)

    @property
    def n_nodes(self) -> int:
        return len(self.inertias)

    def build_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble global M (diagonal) and K (sparse → dense) matrices."""
        n = self.n_nodes
        M = np.zeros(n)
        K = np.zeros((n, n))

        for iner in self.inertias:
            idx = self.inertias.index(iner)
            M[idx] = iner.J

        for sp in self.springs:
            i, j = sp.left_node, sp.right_node
            K[i, i] += sp.k
            K[j, j] += sp.k
            K[i, j] -= sp.k
            K[j, i] -= sp.k

        return M, K

    def solve_eigenvalue(self, n_modes: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Solve generalized eigenvalue problem K·φ = ω²·M·φ.

        Returns (frequencies_Hz, mode_shapes) after removing fixed DOFs.
        """
        M, K = self.build_matrices()
        free = [i for i in range(self.n_nodes) if i not in self.fixed_nodes]
        M_f = np.diag(M)[free][:, free]
        K_f = K[np.ix_(free, free)]

        # Solve M⁻¹K eigenvalue problem (symmetric → use eigh)
        M_f_inv_half = np.diag(1.0 / np.sqrt(np.diag(M_f)))
        A = M_f_inv_half @ K_f @ M_f_inv_half
        eig_vals, eig_vecs = np.linalg.eigh(A)

        # Convert to physical mode shapes
        phi = M_f_inv_half @ eig_vecs

        # Frequencies
        omega_sq = np.maximum(eig_vals, 0.0)  # clip numerical noise
        freqs = np.sqrt(omega_sq) / (2.0 * np.pi)

        if n_modes is not None:
            freqs = freqs[:n_modes]
            phi = phi[:, :n_modes]

        return freqs, phi

    def holzer_table(self, freq_hz: float) -> List[Dict[str, float]]:
        """Holzer method for verifying modal frequencies.

        For fixed-free system: start from first free node with unit amplitude.
        At natural frequency, residual torque at free end ≈ 0.
        """
        omega = 2.0 * np.pi * freq_hz
        n = self.n_nodes

        # Build spring map
        spring_map: Dict[Tuple[int, int], float] = {}
        for sp in self.springs:
            spring_map[(sp.left_node, sp.right_node)] = sp.k
            spring_map[(sp.right_node, sp.left_node)] = sp.k

        # Find first free node
        free_nodes = [i for i in range(n) if i not in self.fixed_nodes]
        if not free_nodes:
            return []

        # Start Holzer sweep from first free node
        theta = np.zeros(n)
        start_node = free_nodes[0]
        theta[start_node] = 1.0

        residual_torque = 0.0
        table = []

        # Sweep from first free node to last
        for i in range(start_node, n):
            # Inertia torque at this node
            inertia_torque = -self.inertias[i].J * omega**2 * theta[i]
            residual_torque += inertia_torque

            row = {
                "node": i,
                "name": self.inertias[i].name,
                "J": self.inertias[i].J,
                "theta": theta[i],
                "inertia_torque": inertia_torque,
                "residual_torque": residual_torque,
            }
            table.append(row)

            # Transmit to next node via spring
            if i < n - 1 and (i, i + 1) in spring_map:
                k = spring_map[(i, i + 1)]
                if abs(k) > 1e-30:
                    theta[i + 1] = theta[i] + residual_torque / k

        return table


def build_uniform_shaft_model(
    shaft: UniformShaftAnalytical,
    N: int,
    propeller_J: float = 0.0,
    engine_J: float = 0.0,
) -> LumpedMassSpringModel:
    """Discretize a uniform shaft into N elements.

    Fixed–free: node 0 (engine end) fixed, node N (propeller end) free.
    """
    model = LumpedMassSpringModel()
    h = shaft.L / N  # element length
    k_elem = shaft.G * shaft.J / h  # element torsional stiffness
    I_elem = shaft.rho * shaft.J * h  # element mass moment of inertia

    # Node 0: engine inertia (or half-element if no engine)
    J0 = engine_J if engine_J > 0 else I_elem / 2.0
    model.add_inertia("engine", J0, 0.0)
    model.fix_node(0)

    # Interior nodes 1 … N-1
    for i in range(1, N):
        model.add_inertia(f"shaft_{i}", I_elem, i * h)

    # Node N: propeller
    JN = propeller_J + I_elem / 2.0
    model.add_inertia("propeller", JN, shaft.L)

    # Springs
    for i in range(N):
        model.add_spring(f"seg_{i}", k_elem, i, i + 1)

    return model


# ─────────────────────────────────────────────────────────────
# 3. Newmark-β transient solver (optimized for diagonal M, sparse K)
# ─────────────────────────────────────────────────────────────

class NewmarkBetaSolver:
    """Average-acceleration Newmark-β (γ=½, β=¼) for M·x'' + C·x' + K·x = F(t).

    Unconditionally stable for linear systems.
    Optimized for diagonal mass matrix and sparse stiffness matrix.
    """

    def __init__(self, M: np.ndarray, C: np.ndarray, K: np.ndarray,
                 gamma: float = 0.5, beta: float = 0.25):
        self.M = M
        self.C = C
        self.K = K
        self.gamma = gamma
        self.beta = beta
        self.n_dof = M.shape[0]
        
        # Extract diagonal of M (handles both 1D and 2D diagonal matrices)
        if M.ndim == 1:
            self.M_diag = M.copy()
        else:
            self.M_diag = np.diag(M).copy()
        
        # Precompute M_inv for element-wise multiplication
        self.M_inv = 1.0 / self.M_diag
        
        # Check if C is zero (common case for structural dynamics)
        self.has_damping = np.any(C != 0)

    def solve(self, t: np.ndarray, F: np.ndarray,
              x0: Optional[np.ndarray] = None,
              v0: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """Time integration.

        Parameters
        ----------
        t : (n_steps+1,) time array
        F : (n_steps+1, n_dof) force array
        x0, v0 : initial conditions (default zero)

        Returns
        -------
        dict with 't', 'x', 'v', 'a', 'energy'
        """
        n_steps = len(t) - 1
        dt = t[1] - t[0]
        n = self.n_dof

        x = np.zeros((n_steps + 1, n))
        v = np.zeros((n_steps + 1, n))
        a = np.zeros((n_steps + 1, n))

        if x0 is not None:
            x[0] = x0
        if v0 is not None:
            v[0] = v0

        # Initial acceleration: a[0] = M^{-1} (F[0] - C v[0] - K x[0])
        a[0] = self.M_inv * (F[0] - self.C @ v[0] - self.K @ x[0])

        # Precompute constants for the time integration loop
        g = self.gamma
        b = self.beta
        inv_b_dt2 = 1.0 / (b * dt**2)
        inv_b_dt = 1.0 / (b * dt)
        coeff_a = (1 - 2 * b) / (2 * b)
        coeff_g_b_dt = g / (b * dt)
        coeff_g_b_m1 = g / b - 1
        coeff_dt_g_b_m2 = dt / 2 * (g / b - 2)
        
        # Build effective stiffness matrix: K_eff = K + g/(b*dt)*C + 1/(b*dt^2)*M
        # For diagonal M: 1/(b*dt^2)*M is just element-wise
        K_eff = self.K + g / (b * dt) * self.C + inv_b_dt2 * np.diag(self.M_diag)
        
        # Convert to sparse and factorize
        K_eff_sparse = sparse.csr_matrix(K_eff)
        lu = splu(K_eff_sparse)

        # Precompute M_diag for element-wise multiplication
        M_diag = self.M_diag

        for i in range(n_steps):
            # Effective force: F_eff = F[i+1] + M @ (inv_b_dt2 * x[i] + inv_b_dt * v[i] + coeff_a * a[i])
            #                        + C @ (coeff_g_b_dt * x[i] + coeff_g_b_m1 * v[i] + coeff_dt_g_b_m2 * a[i])
            
            # For diagonal M: M @ v = M * v (element-wise)
            # term1 = M @ (inv_b_dt2 * x[i] + inv_b_dt * v[i] + coeff_a * a[i])
            term1 = M_diag * (inv_b_dt2 * x[i] + inv_b_dt * v[i] + coeff_a * a[i])
            
            if self.has_damping:
                # term2 = C @ (coeff_g_b_dt * x[i] + coeff_g_b_m1 * v[i] + coeff_dt_g_b_m2 * a[i])
                term2 = self.C @ (coeff_g_b_dt * x[i] + coeff_g_b_m1 * v[i] + coeff_dt_g_b_m2 * a[i])
                F_eff = F[i + 1] + term1 + term2
            else:
                F_eff = F[i + 1] + term1

            x[i + 1] = lu.solve(F_eff)
            a[i + 1] = (inv_b_dt2 * (x[i + 1] - x[i])
                        - inv_b_dt * v[i]
                        - coeff_a * a[i])
            v[i + 1] = (v[i]
                        + dt * ((1 - g) * a[i] + g * a[i + 1]))

        # Energy computation (optimized)
        energy = self._compute_energy(x, v, a, F, dt)

        return {"t": t, "x": x, "v": v, "a": a, "energy": energy}

    def _compute_energy(self, x, v, a, F, dt) -> np.ndarray:
        """Compute total energy at each time step.

        E = ½ vᵀMv + ½ xᵀKx
        """
        n_steps = len(v)
        M_diag = self.M_diag
        energy = np.zeros(n_steps)
        
        for i in range(n_steps):
            KE = 0.5 * np.sum(M_diag * v[i]**2)
            SE = 0.5 * x[i] @ self.K @ x[i]
            energy[i] = KE + SE
        return energy


# ─────────────────────────────────────────────────────────────
# 4. Ice milling excitation model
# ─────────────────────────────────────────────────────────────

@dataclass
class IceMillingExcitation:
    """Ice milling torque pulse model.

    T(t) = T_mean + Σ A_k · sin(2π·k·BPF·t + φ_k)

    BPF = n_blades × RPM / 60
    Phase jitter φ_k adds stochastic content.
    """
    T_mean: float = 50000.0     # Mean torque [N·m]
    n_blades: int = 5           # Number of blades
    RPM: float = 120.0          # Shaft speed [rpm]
    n_harmonics: int = 3        # Number of BPF harmonics
    amplitudes: Optional[List[float]] = None  # Harmonic amplitudes [N·m]
    phase_jitter_std: float = 0.1  # Phase jitter std [rad]
    seed: int = 42

    @property
    def BPF(self) -> float:
        return self.n_blades * self.RPM / 60.0

    def torque(self, t: np.ndarray) -> np.ndarray:
        """Generate torque time history."""
        rng = np.random.RandomState(self.seed)
        T = np.full_like(t, self.T_mean, dtype=float)

        if self.amplitudes is None:
            amps = [self.T_mean * 0.3 / k for k in range(1, self.n_harmonics + 1)]
        else:
            amps = self.amplitudes

        for k, amp in enumerate(amps, 1):
            phi = rng.uniform(-self.phase_jitter_std, self.phase_jitter_std)
            T += amp * np.sin(2 * np.pi * k * self.BPF * t + phi)

        return T


class ShaftTorsionAnalyzer:
    """Uniform circular shaft modal analysis using the existing lumped model."""

    def __init__(self, G, rho, L, D, propeller_J=0.0, engine_J=0.0):
        if min(G, rho, L, D) <= 0 or min(propeller_J, engine_J) < 0:
            raise ValueError("invalid shaft properties")
        self.shaft = UniformShaftAnalytical(G, rho, L, np.pi * D**4 / 32)
        self.propeller_J = propeller_J
        self.engine_J = engine_J

    def modal_analysis(self, N=50, n_modes=4):
        model = build_uniform_shaft_model(
            self.shaft, N, self.propeller_J, self.engine_J)
        numerical, _ = model.solve_eigenvalue(n_modes)
        # Reference is the bare fixed-free uniform shaft, not a loaded shaft.
        return self.shaft.frequencies(len(numerical)), numerical


def _sdof_amplitude(zeta, freq_n, freq, n_cycles, pp_cycles):
    if min(zeta, freq_n, freq) <= 0 or n_cycles < 2 or pp_cycles < 4:
        raise ValueError("invalid oscillator parameters")
    omega_n = 2 * np.pi * freq_n
    omega = 2 * np.pi * freq
    t = np.arange(n_cycles * pp_cycles + 1) / (freq * pp_cycles)
    solver = NewmarkBetaSolver(
        np.array([1.0]), np.array([[2 * zeta * omega_n]]),
        np.array([[omega_n**2]]))
    response = solver.solve(t, np.sin(omega * t)[:, None])["x"][:, 0]
    tail = slice(-pp_cycles * min(10, n_cycles // 2) - 1, None)
    basis = np.column_stack((np.sin(omega*t[tail]), np.cos(omega*t[tail]),
                             np.ones_like(t[tail])))
    fit = np.linalg.lstsq(basis, response[tail], rcond=None)[0]
    return float(np.hypot(fit[0], fit[1]) * omega_n**2)


def sdof_resonance_test(zeta, freq_hz=1.0, n_cycles=100, pp_cycles=80):
    """Measure dynamic amplification at the undamped natural frequency."""
    numerical = _sdof_amplitude(zeta, freq_hz, freq_hz, n_cycles, pp_cycles)
    analytical = 1 / (2 * zeta)
    return {"Q_numerical": numerical, "Q_analytical": analytical,
            "error": abs(numerical - analytical) / analytical}


def sdof_frequency_response(zeta=0.05, freq_n=1.0,
                            freq_range=(0.3, 2.0), n_freq=15):
    """Compare integrated steady harmonic amplification with analytical FRF."""
    ratios = np.linspace(*freq_range, n_freq)
    analytical = 1 / np.sqrt((1 - ratios**2)**2 + (2*zeta*ratios)**2)
    numerical = np.array([
        _sdof_amplitude(zeta, freq_n, freq_n*r, 100, 160) for r in ratios])
    return {"frequency": ratios*freq_n, "analytical": analytical,
            "numerical": numerical, "error": np.abs(numerical-analytical)/analytical}
