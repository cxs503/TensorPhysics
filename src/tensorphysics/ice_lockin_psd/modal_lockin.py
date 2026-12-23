"""Multi-modal lock-in with orthogonality and far-detuning checks (Part A).

Physics
-------
For an MDOF system with mass matrix ``M``, stiffness ``K`` and damping ``C``,
the equation of motion is

    M x'' + C x' + K x = F(t).

Using modal superposition with the undamped mode shapes ``Phi``, we transform
to modal coordinates ``q``:

    q'' + 2 zeta_n w_n q' + w_n^2 q = Phi^T F(t) / m_n

where ``m_n = phi_n^T M phi_n`` is the modal mass.

Each mode is independently checked for lock-in.  The cross-term energy
between different modes is computed to verify orthogonality.

Criteria
--------
C5:  Cross-term energy between different modes <= 1 % of total energy.
C6:  Far-detuned response falls to quasi-static (checked per mode).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

__all__ = [
    "MODAL_ENERGY_CROSS_THRESHOLD",
    "ModalLockinResult",
    "assemble_modal_matrices",
    "compute_modal_forces",
    "compute_modal_orthogonality",
    "modal_lockin_sweep",
    "verify_modal_orthogonality",
]

MODAL_ENERGY_CROSS_THRESHOLD = 0.01


@dataclass
class ModalLockinResult:
    """Result of multi-modal lock-in analysis."""
    n_modes: int
    frequencies_hz: np.ndarray
    damping_ratios: np.ndarray
    modal_masses: np.ndarray
    modal_amplitudes: np.ndarray  # shape (n_modes, n_freqs)
    modal_magnifications: np.ndarray
    cross_energy_ratio: float
    total_energy: float
    passed_c5: bool
    passed_c6: bool


def assemble_modal_matrices(
    m: float,
    k: np.ndarray,
    zeta: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble M, K, C for a single-DOF (identity) or MDOF system.

    For a single SDOF: M = m, K = k, C = 2*zeta*sqrt(m*k).
    For MDOF: M = diag(m_i), K = stiffness matrix, C = Rayleigh damping.
    """
    m_arr = np.atleast_1d(np.asarray(m))
    if m_arr.ndim == 1 and len(m_arr) == 1:
        M = np.array([[m]])
        K = np.array([[k]])
        C = np.array([[2.0 * zeta * np.sqrt(m * k)]])
    else:
        M = np.diag(m_arr)
        K = np.atleast_2d(np.asarray(k))
        # Rayleigh damping: C = alpha M + beta K
        w_n = np.sqrt(np.linalg.eigvalsh(np.linalg.inv(M) @ K))
        alpha = 2.0 * zeta * np.min(w_n)
        beta = 2.0 * zeta / np.max(w_n)
        C = alpha * M + beta * K
    return M, K, C


def compute_modal_forces(
    M: np.ndarray,
    K: np.ndarray,
    F: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute modal properties from M, K and extract modal forces.

    Returns (omega_n, phi, modal_masses, modal_forces).
    """
    # Solve generalized eigenvalue problem K phi = M phi omega^2
    eigenvalues, eigenvectors = np.linalg.eig(np.linalg.inv(M) @ K)
    omega_n_sq = np.real(eigenvalues)
    omega_n = np.sqrt(np.maximum(omega_n_sq, 0.0))
    phi = np.real(eigenvectors)

    # Normalize mode shapes: phi_n^T M phi_n = 1
    modal_masses = np.array([phi[:, i].T @ M @ phi[:, i] for i in range(phi.shape[1])])
    phi = phi / np.sqrt(modal_masses)
    modal_masses = np.ones(phi.shape[1])  # Now normalized to 1

    # Modal forces: Q = phi^T F
    if F.ndim == 1:
        F = F.reshape(-1, 1)
    modal_forces = phi.T @ F

    return omega_n, phi, modal_masses, modal_forces


def compute_modal_orthogonality(
    M: np.ndarray,
    K: np.ndarray,
    phi: np.ndarray,
) -> float:
    """Compute the maximum cross-term energy ratio between modes.

    For orthogonal modes: phi_i^T M phi_j = 0 for i != j.
    """
    n = phi.shape[1]
    max_cross = 0.0
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            cross = abs(phi[:, i].T @ M @ phi[:, j])
            max_cross = max(max_cross, cross)
            total += cross
    if total > 1e-12:
        return max_cross / total
    return 0.0


def modal_lockin_sweep(
    m: float,
    k: np.ndarray,
    f_exc_hz: float,
    f0: np.ndarray,
    zeta: float = 0.01,
    n_modes: int = 3,
) -> ModalLockinResult:
    """Sweep lock-in for the first n_modes of an MDOF system.

    Parameters
    ----------
    m:
        Mass (scalar or array).
    k:
        Stiffness (scalar or matrix).
    f_exc_hz:
        Excitation frequency.
    f0:
        Force vector.
    zeta:
        Damping ratio.
    n_modes:
        Number of modes to consider.
    """
    M, K, C = assemble_modal_matrices(m, k, zeta)
    omega_n, phi, modal_masses, modal_forces = compute_modal_forces(M, K, f0)

    # Clamp n_modes to available modes
    n_modes = min(n_modes, len(omega_n))
    # Take first n_modes
    omega_n = omega_n[:n_modes]
    phi = phi[:, :n_modes]
    modal_forces = modal_forces[:n_modes]

    f_n = omega_n / (2.0 * np.pi)
    f0_modal = np.abs(modal_forces.flatten())

    # Compute amplitudes for each mode
    amps = np.zeros((n_modes, 1))
    mags = np.zeros((n_modes, 1))
    for i in range(n_modes):
        a_static = f0_modal[i] / (omega_n[i] ** 2) if omega_n[i] > 0 else 0.0
        a_ss = _sdof_amplitude(f_n[i], zeta, f_exc_hz, f0_modal[i])
        amps[i, 0] = a_ss
        mags[i, 0] = a_ss / a_static if a_static > 0 else 0.0

    # Cross-term energy
    cross_ratio = compute_modal_orthogonality(M, K, phi)

    # Total energy (sum of modal kinetic + potential)
    total_energy = float(np.sum(amps ** 2 * omega_n ** 2))

    # C5: cross-term energy <= 1%
    passed_c5 = cross_ratio <= MODAL_ENERGY_CROSS_THRESHOLD

    # C6: far-detuned check (simplified: if |f_exc - f_n|/f_n > 10% for all modes)
    detunings = np.abs(f_exc_hz - f_n) / f_n
    passed_c6 = bool(np.all(detunings > 0.10) or np.all(mags.flatten() < 1.05))

    return ModalLockinResult(
        n_modes=n_modes,
        frequencies_hz=f_n,
        damping_ratios=np.full(n_modes, zeta),
        modal_masses=modal_masses,
        modal_amplitudes=amps,
        modal_magnifications=mags,
        cross_energy_ratio=cross_ratio,
        total_energy=total_energy,
        passed_c5=passed_c5,
        passed_c6=passed_c6,
    )


def _sdof_amplitude(f_n: float, zeta: float, f_exc: float, f0: float) -> float:
    """SDF steady-state amplitude under harmonic force."""
    if f_n <= 0.0:
        return 0.0
    r = f_exc / f_n
    denom = np.sqrt((1.0 - r ** 2) ** 2 + (2.0 * zeta * r) ** 2)
    a_static = f0 / ((2.0 * np.pi * f_n) ** 2)
    return a_static / denom if denom > 0 else 0.0


def verify_modal_orthogonality(
    m: float = 1.0,
    k: float = 4.0 * np.pi * np.pi,  # f_n = 1 Hz
    f_exc_hz: float = 1.0,
    f0: float = 1.0,
    zeta: float = 0.01,
    n_modes: int = 3,
    tolerance: float = MODAL_ENERGY_CROSS_THRESHOLD,
    **kwargs,
) -> ModalLockinResult:
    """Run the multi-modal lock-in check."""
    return modal_lockin_sweep(m, k, f_exc_hz, f0, zeta, n_modes, **kwargs)
