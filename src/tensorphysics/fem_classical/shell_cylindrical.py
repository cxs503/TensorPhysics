"""Cylindrical shell axial-compression buckling solver.

Thin isotropic cylindrical shell under uniform axial compression, simply
supported ends (w = 0, free rotation), periodic in the circumferential
direction.  Two complementary routes are provided:

1. **Donnell closed form / semi-analytical** — the buckling load of each
   (m, n) mode from Donnell's shallow-shell stability equations,

       N_cr(m, n) = D (a^2 + b^2)^2 / a^2 + E t a^2 / (R^2 (a^2 + b^2)^2)

   with ``a = m pi / L`` and ``b = n / R``.  Minimised over the wave numbers
   it recovers the classical Timoshenko & Gere result
   ``sigma_cr = E / sqrt(3 (1 - nu^2)) * t / R``.

2. **Semi-analytical mixed finite element (w, Phi)** — axial direction
   discretised with cubic Hermite elements for both the transverse
   displacement ``w`` and the Airy stress function ``Phi``; circumferential
   direction discretised with a ring of ``n_circ_elements`` elements, whose
   discrete Fourier basis ``n = 0 .. n_circ_elements/2`` (finite-strip
   method) decouples the ring exactly.  The coupled variational functional is

       Pi(w, Phi) = 1/2 int [ D (lap w)^2 - (1/(E t)) (lap Phi)^2
                              - (2/R) Phi w_xx ] dA

   whose stationarity gives the Donnell compatibility equation
   ``lap^4 Phi = -(E t / R) w_xx`` and the stability equation.  ``Phi`` is
   eliminated by a Schur complement so the remaining problem in ``w`` is a
   standard symmetric generalised eigenproblem ``K_red w = lambda K_G w``.

The membrane (extensional) stiffness of the classical Donnell expression is
``E t`` (NOT ``E t / (1 - nu^2)``: the ``1/(1-nu^2)`` factor belongs to the
bending rigidity only).  Using the plane-stress extensional stiffness in the
membrane term inflates the critical load by ``sqrt(1/(1-nu^2))`` (4.83 % for
nu = 0.3); this module uses the classical ``E t``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

__all__ = ["CylindricalShellBuckling"]


# ---------------------------------------------------------------------------
# 1D cubic Hermite basis on [0, le] with DOFs [f(0), f'(0), f(le), f'(le)]
# ---------------------------------------------------------------------------
def _hermite_1d(le: float, s: float):
    """Value, first and second x-derivatives of the cubic Hermite basis."""
    h = np.array([
        1.0 - 3.0 * s ** 2 + 2.0 * s ** 3,
        le * (s - 2.0 * s ** 2 + s ** 3),
        3.0 * s ** 2 - 2.0 * s ** 3,
        le * (-s ** 2 + s ** 3),
    ])
    dh = np.array([
        (-6.0 * s + 6.0 * s ** 2) / le,
        1.0 - 4.0 * s + 3.0 * s ** 2,
        (6.0 * s - 6.0 * s ** 2) / le,
        -2.0 * s + 3.0 * s ** 2,
    ])
    ddh = np.array([
        (-6.0 + 12.0 * s) / le ** 2,
        (-4.0 + 6.0 * s) / le,
        (6.0 - 12.0 * s) / le ** 2,
        (-2.0 + 6.0 * s) / le,
    ])
    return h, dh, ddh


@dataclass(frozen=True)
class CylindricalShellBuckling:
    """Thin cylindrical shell under axial compression.

    Parameters
    ----------
    R : float
        Mid-surface radius [m].
    L : float
        Shell length [m].
    t : float
        Wall thickness [m].
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio.
    n_axial : int
        Number of axial elements.
    n_circ : int
        Maximum circumferential wave number scanned by the closed-form
        (semi-analytical) Donnell minimum.
    n_circ_elements : int
        Number of circumferential elements (nodes) of the finite-element
        ring.  The discrete Fourier basis of the ring resolves wave numbers
        ``0 .. n_circ_elements // 2``; the Nyquist-limit check is that the
        critical wave number stays below ``n_circ_elements / 2``.
    """

    R: float
    L: float
    t: float
    E: float
    nu: float
    n_axial: int
    n_circ: int
    n_circ_elements: int = 64

    # ------------------------------------------------------------- stiffness
    @property
    def D(self) -> float:
        """Flexural rigidity per unit width [N m]."""
        return self.E * self.t ** 3 / (12.0 * (1.0 - self.nu ** 2))

    @property
    def C(self) -> float:
        """Donnell extensional (membrane) stiffness per unit width [N/m].

        ``C = E t`` (``1/(1-nu^2)`` is part of the bending integral only).
        """
        return self.E * self.t

    @property
    def le(self) -> float:
        """Axial element length [m]."""
        return self.L / self.n_axial

    # ------------------------------------------------------------ closed form
    def classical_buckling_stress(self) -> float:
        """Classical critical buckling stress (Timoshenko & Gere, Sec. 11.2)."""
        from .analytical import classical_cylindrical_shell_buckling_stress
        return classical_cylindrical_shell_buckling_stress(
            self.E, self.nu, self.t, self.R
        )

    def analytical_Ncr_for_mode(self, m: int, n: int) -> float:
        """Donnell buckling load (force/width) [N/m] for mode (m, n).

        ``N_cr = D (a^2 + b^2)^2 / a^2 + E t a^2 / (R^2 (a^2 + b^2)^2)``
        with ``a = m pi / L`` and ``b = n / R``.
        """
        alpha = m * math.pi / self.L
        beta = n / self.R
        D_val = self.D
        C_val = self.C
        s = alpha ** 2 + beta ** 2
        return D_val * s ** 2 / alpha ** 2 + C_val * alpha ** 2 / (
            self.R ** 2 * s ** 2
        )

    def analytical_min_buckling(self, m_max: int = 30) -> Dict[str, float]:
        """Minimum of the Donnell closed form over ``1 <= m <= m_max``,
        ``1 <= n <= n_circ``.

        Returns
        -------
        dict
            N_cr [N/m], sigma_cr [Pa], m_crit, n_crit.
        """
        best_N = float("inf")
        best_m, best_n = -1, -1
        for m in range(1, m_max + 1):
            for n in range(1, self.n_circ + 1):
                N_cr = self.analytical_Ncr_for_mode(m, n)
                if N_cr < best_N:
                    best_N = N_cr
                    best_m, best_n = m, n
        return {
            "N_cr": float(best_N),
            "sigma_cr": float(best_N / self.t),
            "m_crit": int(best_m),
            "n_crit": int(best_n),
        }

    # -------------------------------------------------- semi-analytical FEM
    def _mixed_element(self, beta: float, ngp: int = 4
                       ) -> Tuple[np.ndarray, np.ndarray]:
        """Element matrices of the mixed (w, Phi) Donnell strip.

        Local DOF vector (8): ``[w0, w0', w1, w1', Phi0, Phi0', Phi1, Phi1']``
        with derivatives with respect to the axial coordinate x.

        For a circumferential wave number ``n`` (``beta = n / R``):

        * bending / membrane operators: ``lap u = u'' - beta^2 u`` so that
          ``int (lap u)^2 dx = int (u''^2 + 2 beta^2 u'^2 + beta^4 u^2) dx``
          for a function vanishing at the ends (boundary terms drop);
        * coupling: ``-(1/R) int Phi w'' dx``;
        * geometric stiffness (unit axial compression): ``int w' delta w' dx``.

        Returns
        -------
        K : ndarray, shape (8, 8)
            Symmetric mixed stiffness (indefinite: positive on w, negative on
            Phi).
        KG : ndarray, shape (8, 8)
            Geometric stiffness (w block only).
        """
        le = self.le
        D_val = self.D
        C_val = self.C
        beta2 = beta * beta
        gp, gw = np.polynomial.legendre.leggauss(ngp)
        Kww = np.zeros((4, 4))
        Kpp = np.zeros((4, 4))
        Kwp = np.zeros((4, 4))
        KG = np.zeros((4, 4))
        for xi, wi in zip(gp, gw):
            s = 0.5 * (xi + 1.0)
            wgt = 0.5 * wi * le
            h, dh, ddh = _hermite_1d(le, s)
            op = (np.outer(ddh, ddh)
                  + 2.0 * beta2 * np.outer(dh, dh)
                  + beta2 ** 2 * np.outer(h, h))
            Kww += wgt * D_val * op
            Kpp += -wgt * (1.0 / C_val) * op
            Kwp += -wgt * (1.0 / self.R) * np.outer(ddh, h)
            KG += wgt * np.outer(dh, dh)
        K = np.zeros((8, 8))
        K[0:4, 0:4] = Kww
        K[4:8, 4:8] = Kpp
        K[0:4, 4:8] = Kwp
        K[4:8, 0:4] = Kwp.T
        KGf = np.zeros((8, 8))
        KGf[0:4, 0:4] = KG
        return K, KGf

    def _assemble_mixed(self, n: int, constrained: bool = True
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble the global mixed (w, Phi) matrices for wave number ``n``.

        Global DOF layout: node ``i`` (i = 0..n_axial) carries
        ``[w, w_x, Phi, Phi_x]`` at ``4*i .. 4*i+3``.

        With ``constrained=True`` the simply supported end conditions
        ``w = 0`` and ``Phi = 0`` are applied through :meth:`_free_dofs`.
        """
        beta = n / self.R
        Ke, KGe = self._mixed_element(beta)
        ndof = 4 * (self.n_axial + 1)
        K = np.zeros((ndof, ndof))
        KG = np.zeros((ndof, ndof))
        for e in range(self.n_axial):
            gl = np.array([
                4 * e, 4 * e + 1,
                4 * (e + 1), 4 * (e + 1) + 1,
                4 * e + 2, 4 * e + 3,
                4 * (e + 1) + 2, 4 * (e + 1) + 3,
            ])
            K[np.ix_(gl, gl)] += Ke
            KG[np.ix_(gl, gl)] += KGe
        return K, KG

    def _free_dofs(self) -> Tuple[np.ndarray, np.ndarray]:
        """Free ``w`` and ``Phi`` DOF indices for simply supported ends."""
        w_free, p_free = [], []
        for i in range(self.n_axial + 1):
            for d in (0, 1):
                if not (i in (0, self.n_axial) and d == 0):
                    w_free.append(4 * i + d)
            for d in (2, 3):
                if not (i in (0, self.n_axial) and d == 2):
                    p_free.append(4 * i + d)
        return np.array(w_free), np.array(p_free)

    def fem_mode_buckling(self, n: int) -> Dict[str, float]:
        """Semi-analytical FEM buckling load of circumferential wave number n.

        ``Phi`` is eliminated by the Schur complement
        ``K_red = K_ww - K_wp K_pp^{-1} K_pw`` of the mixed functional, leaving
        the symmetric generalised eigenproblem
        ``K_red w = lambda K_G w``.  Returns the smallest positive eigenvalue
        ``lambda`` = buckling load ``N_cr`` [N/m].
        """
        K, KG = self._assemble_mixed(n, constrained=True)
        wf, pf = self._free_dofs()
        Kww = K[np.ix_(wf, wf)]
        Kwp = K[np.ix_(wf, pf)]
        Kpp = K[np.ix_(pf, pf)]
        KGw = KG[np.ix_(wf, wf)]
        Kred = Kww - Kwp @ np.linalg.solve(Kpp, Kwp.T)
        Kred = 0.5 * (Kred + Kred.T)
        KGw = 0.5 * (KGw + KGw.T)
        # symmetric positive definite reduction: K_G = L L^T
        Lc = np.linalg.cholesky(KGw)
        Li = np.linalg.inv(Lc)
        A = Li @ Kred @ Li.T
        A = 0.5 * (A + A.T)
        vals = np.linalg.eigvalsh(A)
        pos = vals[vals > 1e-6 * max(vals[-1], 1.0)]
        if len(pos) == 0:
            return {"N_cr": float("nan"), "sigma_cr": float("nan"),
                    "n": int(n), "m_crit": -1}
        # eigenvector of the smallest positive eigenvalue
        evals, evecs = np.linalg.eigh(A)
        idx = int(np.argmin(np.where(evals > 1e-6 * max(evals[-1], 1.0),
                                     evals, np.inf)))
        mode = evecs[:, idx]
        # map back: w_free = Li^T mode (same eigenvalue problem in w space)
        w_vec = np.zeros(4 * (self.n_axial + 1))
        w_vec[wf] = np.linalg.solve(Lc.T, mode)
        w_nodes = self._nodal_w(w_vec)
        m_crit = self._axial_half_waves_from_nodes(w_nodes)
        lam = float(evals[idx])
        return {
            "N_cr": lam,
            "sigma_cr": lam / self.t,
            "n": int(n),
            "m_crit": int(m_crit),
            "w_nodes": w_nodes,
        }

    def _nodal_w(self, w_vec: np.ndarray) -> np.ndarray:
        """Nodal transverse displacement of an eigenmode (normalised to max 1)."""
        w_nodes = np.array([w_vec[4 * i] for i in range(self.n_axial + 1)])
        mx = np.max(np.abs(w_nodes))
        return w_nodes / mx if mx > 0 else w_nodes

    def _axial_half_waves_from_nodes(self, w_nodes: np.ndarray) -> int:
        """Count axial half-waves of the eigenmode from the nodal w values."""
        interior = w_nodes[1:-1]
        # sign changes between consecutive samples, ignoring zeros
        nz = interior[np.abs(interior) > 1e-8]
        if len(nz) < 2:
            return 1
        changes = int(np.sum(np.diff(np.sign(nz)) != 0))
        return changes + 1

    def fem_buckling_analysis(self, n_theta: int = None,
                              n_min: int = 1) -> Dict[str, float]:
        """Circumferential scan of the semi-analytical FEM buckling problem.

        The circumferential direction is discretised with a ring of
        ``n_theta`` elements (``n_circ_elements`` when not given).  The ring
        is circulant, therefore the discrete Fourier basis
        ``n = 0 .. n_theta // 2`` block-diagonalises it exactly; the critical
        mode is the minimum over this set (the axisymmetric ``n = 0`` sector
        is excluded: it carries the radial-expansion gauge mode of the
        shallow-shell kinematics and is handled by the BCs/negative control).
        """
        n_theta = int(self.n_circ_elements if n_theta is None else n_theta)
        n_max = n_theta // 2
        per_n: List[Dict[str, float]] = []
        modes: Dict[int, np.ndarray] = {}
        for n in range(max(1, n_min), n_max + 1):
            res = self.fem_mode_buckling(n)
            if np.isfinite(res["N_cr"]):
                modes[int(n)] = res["w_nodes"]
                per_n.append({k: v for k, v in res.items() if k != "w_nodes"})
        if not per_n:
            return {"sigma_cr": float("nan"), "N_cr": float("nan"),
                    "n_crit": -1, "m_crit": -1,
                    "n_theta_elements": n_theta, "nyquist_n": n_max,
                    "critical_wave_resolved": False, "per_n": per_n}
        best = min(per_n, key=lambda r: r["N_cr"])
        return {
            "sigma_cr": float(best["sigma_cr"]),
            "N_cr": float(best["N_cr"]),
            "n_crit": int(best["n"]),
            "m_crit": int(best["m_crit"]),
            "n_theta_elements": n_theta,
            "nyquist_n": n_max,
            "critical_wave_resolved": bool(best["n"] < n_max),
            "w_nodes_crit": [float(v) for v in modes[int(best["n"])]],
            "per_n": per_n,
        }

    def buckling_analysis(self) -> Dict[str, float]:
        """Eigenvalue buckling of the most critical circumferential mode.

        Semi-analytical FEM (mixed w/Phi Hermite strip, corrected Donnell
        membrane stiffness, Schur-eliminated Airy function).

        Returns
        -------
        dict
            sigma_cr [Pa], n_crit, lam_cr [N/m], m_crit.
        """
        res = self.fem_buckling_analysis()
        return {
            "sigma_cr": float(res["sigma_cr"]),
            "n_crit": int(res["n_crit"]),
            "lam_cr": float(res["N_cr"]),
            "m_crit": int(res["m_crit"]),
        }

    # ------------------------------------------------------- negative control
    def condition_number_no_bc(self) -> float:
        """Condition number of the stiffness matrix WITHOUT boundary conditions.

        Uses the axisymmetric (n = 0) sector of the mixed Donnell strip: with
        no supports the shell admits rigid-body axial translations
        (``w = const`` and ``w = a + b x`` with ``Phi = 0``) as well as the
        ``Phi`` gauge modes, so the stiffness matrix is singular (condition
        number set by floating-point round-off, >> 1e14).
        """
        K, _ = self._assemble_mixed(0, constrained=False)
        s = np.linalg.svd(K, compute_uv=False)
        return float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
