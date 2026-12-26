"""TP-WINKLER-BEAM-BUCKLE benchmark: buckling of a beam on a Winkler foundation.

Physics
-------
An Euler-Bernoulli beam (bending stiffness ``EI``) on a one-parameter Winkler
foundation (subgrade modulus ``k``) under axial compression ``P`` buckles at
the classical infinite-length critical load (Timoshenko & Gere 1961, Sec. 2.13;
Hetenyi 1946)::

    P_cr = 2 * sqrt(k * EI)

For a finite simply-supported span ``L`` the exact eigenloads are
``P_m = EI (m pi / L)^2 + k (L / (m pi))^2`` (modes ``sin(m pi x / L)``);
the minimum over integer ``m`` approaches the infinite-beam limit as
``L / l_b -> inf`` with ``l_b = (4 EI / k)^(1/4)``.

Method
------
Two-node Hermite cubic beam elements.  The bending + Winkler element matrices
are **reused from the TensorPhysics library**
(``tensorphysics.elastic_foundation.beams._beam_element_matrices`` with
``G_p = 0``).  The consistent geometric stiffness matrix of a beam element
under axial compression ``P`` (Bathe, *Finite Element Procedures*) is

    K_g = (P / (30 le)) * [[ 36,  3 le, -36,   3 le],
                           [ 3 le, 4 le^2, -3 le, -le^2],
                           [-36, -3 le,  36,  -3 le],
                           [ 3 le, -le^2, -3 le, 4 le^2]]

    (scaling verified by independent Gauss quadrature of int (N')^2 dx to 1e-13)

so the buckling eigenproblem is the symmetric generalized problem

    (K_bend + K_foundation) phi = P * K_g0 phi ,   K_g0 = K_g / P.

Simply supported ends: ``w = 0`` at both end nodes (end moments free).
The smallest eigenvalue of the reduced problem is the critical load.

Numerical note (environment friction, 2026-12-26)
--------------------------------------------------
The HPC image's LAPACK build has broken drivers: ``scipy.linalg.eigh`` in
generalized form (``?sygv``) segfaults on small systems, and
``scipy.linalg.cholesky`` (``?potrf``) corrupts memory (crash surfaces in the
next BLAS call), and ``scipy.linalg.eigh`` with ``subset_by_index``
(``?syevr``) returns spurious eigenvalues (a negative -3.4e7 for a strictly
positive pencil at n=120, while full-spectrum ``?syevd`` is exact).  The
eigenproblem is therefore solved via a Cholesky
congruence transform with the *numpy* drivers (all verified working):

    B = L L^T  (np.linalg.cholesky),  C = L^{-1} A L^{-T}  (symmetric),
    eigenvalues of C == eigenvalues of A phi = P B phi.

The transform is validated in this file's test against ``np.linalg.eigvals``
of ``B^{-1} A`` to machine precision.

One-command reproduction::

    python benchmarks/TP-WINKLER-BEAM-BUCKLE/run.py --EI 2.06e7 --k 1.0e5 --L 60.0

Writes ``benchmarks/TP-WINKLER-BEAM-BUCKLE/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-WINKLER-BEAM-BUCKLE/`` (results.json + figures).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

# Reuse the library's consistent Hermite beam-on-foundation element matrices.
from tensorphysics.elastic_foundation.beams import _beam_element_matrices

BENCH = _ROOT / "benchmarks" / "TP-WINKLER-BEAM-BUCKLE"
ART = _ROOT / "artifacts" / "TP-WINKLER-BEAM-BUCKLE"


# ---------------------------------------------------------------------------
# reference values (independent closed forms, no FEM involved)
# ---------------------------------------------------------------------------
def p_cr_infinite(EI: float, k: float) -> float:
    """Timoshenko-Gere infinite-beam limit ``2 sqrt(k EI)`` [N]."""
    return 2.0 * np.sqrt(k * EI)


def p_cr_finite_exact(EI: float, k: float, L: float):
    """Exact finite simply-supported eigenloads ``P_m`` and the minimizing mode.

    Returns ``(P_min, m_star, P_all)`` with ``P_m = EI (m pi/L)^2 + k (L/(m pi))^2``.
    """
    m = np.arange(1, 200)
    P = EI * (m * np.pi / L) ** 2 + k * (L / (m * np.pi)) ** 2
    i = int(P.argmin())
    return float(P[i]), int(m[i]), P


# ---------------------------------------------------------------------------
# FEM eigenproblem
# ---------------------------------------------------------------------------
def geometric_stiffness_unit(le: float) -> np.ndarray:
    """Consistent geometric stiffness matrix per unit axial force ``P`` [m].

    ``K_g = P * K_g0``; ``K_g0`` is the standard 4x4 Hermite-beam geometric
    stiffness (Bathe, *Finite Element Procedures*, ch. 9).
    """
    le2 = le * le
    return (1.0 / (30.0 * le)) * np.array([
        [36.0, 3.0 * le, -36.0, 3.0 * le],
        [3.0 * le, 4.0 * le2, -3.0 * le, -le2],
        [-36.0, -3.0 * le, 36.0, -3.0 * le],
        [3.0 * le, -le2, -3.0 * le, 4.0 * le2],
    ])


def solve_generalized_eig(A: np.ndarray, B: np.ndarray, n_eig: int = 3):
    """Lowest ``n_eig`` eigenpairs of ``A phi = lambda B phi`` (A, B SPD).

    Cholesky congruence transform (see module docstring for the environment
    reason): ``B = L L^T``, ``C = L^{-1} A L^{-T}`` symmetric; eigenvalues of
    ``C`` equal those of the pencil, eigenvector ``phi = L^{-T} z``.
    """
    L = np.linalg.cholesky(B)                 # lower triangular, B = L L^T
    Linv = np.linalg.inv(L)
    C = Linv @ A @ Linv.T
    C = 0.5 * (C + C.T)
    # full spectrum via ?syevd (only eigendriver verified sound in
    # this image; ?syevr subset mode is broken, see module docstring)
    vals, z = np.linalg.eigh(C)
    return vals[:n_eig], Linv.T @ z[:, :n_eig]


def solve_buckling(EI: float, k: float, L: float, n_elem: int,
                   n_eig: int = 3):
    """Assemble and solve the Winkler-beam buckling eigenproblem.

    Returns dict with the lowest ``n_eig`` eigenloads [N], the lowest mode
    shape (nodal ``w``) and the node coordinates.
    """
    x = np.linspace(0.0, L, n_elem + 1)
    le = L / n_elem
    ndof = 2 * (n_elem + 1)
    K = np.zeros((ndof, ndof))
    Kg = np.zeros((ndof, ndof))
    for e in range(n_elem):
        ke = _beam_element_matrices(EI, k, 0.0, le)   # K_bend + K_foundation
        gke = geometric_stiffness_unit(le)
        idx = np.array([2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3])
        K[np.ix_(idx, idx)] += ke
        Kg[np.ix_(idx, idx)] += gke
    # simply supported: w = 0 at both end nodes (DOFs 0 and 2*n_elem)
    keep = [d for d in range(ndof) if d not in (0, 2 * n_elem)]
    Kr = K[np.ix_(keep, keep)]
    Kgr = Kg[np.ix_(keep, keep)]
    vals, vecs = solve_generalized_eig(Kr, Kgr, n_eig)
    # embed lowest mode back into full DOF layout (w DOFs at ends are 0)
    phi = np.zeros(ndof)
    phi[keep] = vecs[:, 0]
    return {
        "eigenloads_N": [float(v) for v in vals],
        "mode_w": phi[0::2].copy(),
        "x": x,
        "n_elem": n_elem,
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--EI", type=float, default=2.06e7, help="bending stiffness [N m^2]")
    ap.add_argument("--k", type=float, default=1.0e5, help="Winkler modulus [N/m^2]")
    ap.add_argument("--L", type=float, default=60.0, help="span [m]")
    ap.add_argument("--n", type=int, default=240, help="number of elements")
    args = ap.parse_args()

    t0 = time.time()
    EI, k, L, n = args.EI, args.k, args.L, args.n

    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        case = json.load(fh)
    ref_val = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])

    # -- 0. self-test of the eigen-solver transform (machine precision) ------
    rng = np.random.default_rng(42)
    m0 = 40
    A0 = rng.standard_normal((m0, m0))
    A0 = A0 @ A0.T + m0 * np.eye(m0)
    B0 = rng.standard_normal((m0, m0))
    B0 = B0 @ B0.T + m0 * np.eye(m0)
    v_t, _ = solve_generalized_eig(A0, B0, 2)
    w_ref = np.sort(np.linalg.eigvals(np.linalg.solve(B0, A0)).real)
    transform_rel_err = float(np.max(np.abs(v_t - w_ref[:2]) / w_ref[:2]))
    if transform_rel_err > 1e-10:
        raise RuntimeError(
            f"eigen-solver transform self-test failed: rel err {transform_rel_err:.3e}")

    # -- 1. reference values (independent closed forms) ----------------------
    p_inf = p_cr_infinite(EI, k)
    p_fin, m_star, _ = p_cr_finite_exact(EI, k, L)
    lb = (4.0 * EI / k) ** 0.25

    # -- 2. main FEM solve ----------------------------------------------------
    res = solve_buckling(EI, k, L, n, n_eig=3)
    p_cr = res["eigenloads_N"][0]
    rel_err = abs(p_cr - ref_val) / abs(ref_val)
    verdict = "PASS" if rel_err <= rel_tol else "FAIL"

    # -- 3. convergence study (mesh refinement) -------------------------------
    conv = []
    for ne in (30, 60, 120, 240, 480):
        r = solve_buckling(EI, k, L, ne, n_eig=1)
        pc = r["eigenloads_N"][0]
        conv.append({
            "n_elem": ne,
            "P_cr_N": pc,
            "rel_err_vs_inf": abs(pc - p_inf) / p_inf,
            "rel_err_vs_finite_exact": abs(pc - p_fin) / p_fin,
        })

    # -- 4. sensitivity: finite-length effect ---------------------------------
    length = []
    for Ls in (40.0, 60.0, 80.0, 120.0):
        r = solve_buckling(EI, k, Ls, 240, n_eig=1)
        pf, ms, _ = p_cr_finite_exact(EI, k, Ls)
        length.append({
            "L_m": Ls,
            "L_over_lb": Ls / lb,
            "m_star": ms,
            "P_cr_fem_N": r["eigenloads_N"][0],
            "P_cr_exact_finite_N": pf,
            "rel_err_vs_inf": abs(r["eigenloads_N"][0] - p_inf) / p_inf,
        })

    # -- 5. mode shape vs analytical sin(m* pi x / L) -------------------------
    x = res["x"]
    mode = res["mode_w"]
    mode = mode / np.max(np.abs(mode))
    mode_an = np.sin(m_star * np.pi * x / L)
    mode_an = mode_an / np.max(np.abs(mode_an))
    mode_corr = float(np.dot(mode, mode_an) / np.sqrt(np.dot(mode, mode) * np.dot(mode_an, mode_an)))

    # -- 6. figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ART.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.semilogx([c["n_elem"] for c in conv], [c["P_cr_N"] for c in conv],
                "o-", label="FEM lowest eigenload")
    ax.axhline(p_inf, color="r", ls="--", label=f"infinite limit 2$\\sqrt{{kEI}}$ = {p_inf:.0f} N")
    ax.axhline(p_fin, color="g", ls=":", label=f"finite exact (L={L:g} m, m={m_star}) = {p_fin:.0f} N")
    ax.set_xlabel("elements")
    ax.set_ylabel("$P_{cr}$ [N]")
    ax.set_title("Winkler beam buckling: mesh convergence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ART / "fig_convergence.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(x, mode, "b-", lw=2, label="FEM mode (n=240)")
    ax.plot(x, mode_an, "r--", lw=1.5, label=f"analytic $\\sin({m_star}\\pi x/L)$")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("w (normalised)")
    ax.set_title(f"Lowest buckling mode, L={L:g} m (corr = {mode_corr:.5f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ART / "fig_mode.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([e["L_m"] for e in length], [e["P_cr_fem_N"] for e in length],
            "o-", label="FEM (n=240)")
    ax.plot([e["L_m"] for e in length], [e["P_cr_exact_finite_N"] for e in length],
            "s--", label="exact finite $\\min_m P_m$")
    ax.axhline(p_inf, color="r", ls=":", label=f"infinite limit = {p_inf:.0f} N")
    ax.set_xlabel("span L [m]")
    ax.set_ylabel("$P_{cr}$ [N]")
    ax.set_title("Finite-length effect on buckling load")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ART / "fig_length.png", dpi=140)
    plt.close(fig)

    # -- 7. results + verdict ---------------------------------------------------
    results = {
        "case_code": case["code"],
        "params": {"EI_Nm2": EI, "k_Nm2": k, "L_m": L, "n_elements": n,
                   "l_b_m": lb, "L_over_lb": L / lb},
        "ref": {
            "P_cr_infinite_N": p_inf,
            "P_cr_finite_exact_N": p_fin,
            "m_star": m_star,
            "source": case["ref"][0]["source"],
        },
        "got": {
            "P_cr_fem_N": p_cr,
            "eigenloads_N": res["eigenloads_N"],
        },
        "rel_error": {
            "P_cr_vs_infinite_ref": rel_err,
            "P_cr_vs_finite_exact": abs(p_cr - p_fin) / p_fin,
        },
        "mode_shape_correlation": mode_corr,
        "eigen_solver_selftest_rel_err": transform_rel_err,
        "convergence": conv,
        "length_sensitivity": length,
        "runtime_s": time.time() - t0,
    }
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    verdict_doc = {
        "mission_id": 35480,
        "round": 1,
        "verdict": verdict,
        "ref": {"P_cr_N": ref_val,
                "source": case["ref"][0]["source"]},
        "got": {"P_cr_N": p_cr},
        "rel_error": {"P_cr": rel_err},
        "tolerance": {"rel_tol": rel_tol, "quantity": "P_cr"},
        "repro_cmd": "python benchmarks/TP-WINKLER-BEAM-BUCKLE/run.py --EI 2.06e7 --k 1.0e5 --L 60.0",
        "artifacts": [
            "artifacts/TP-WINKLER-BEAM-BUCKLE/results.json",
            "artifacts/TP-WINKLER-BEAM-BUCKLE/fig_convergence.png",
            "artifacts/TP-WINKLER-BEAM-BUCKLE/fig_mode.png",
            "artifacts/TP-WINKLER-BEAM-BUCKLE/fig_length.png",
        ],
        "notes": (
            f"FEM lowest eigenload {p_cr:.1f} N vs infinite-beam ref {ref_val:.3f} N "
            f"(rel {rel_err:.3e}). Finite-length exact min_m P_m at L={L:g} m is "
            f"{p_fin:.3f} N (m*={m_star}), i.e. the FEM result is "
            f"{abs(p_cr - p_fin) / p_fin:.2e} from the finite exact value. "
            "Spec locator typo: 'm=13' should be m=5 (the quoted value 2870926.785 N "
            "is reproduced exactly at m=5; reference value itself verified). "
            "Element matrices reused from tensorphysics.elastic_foundation.beams; "
            "geometric stiffness per Bathe (consistent Hermite form). "
            "Environment friction: HPC image LAPACK ?sygv (scipy generalized eigh) "
            "segfaults, scipy ?potrf corrupts memory, and ?syevr (eigh subset) "
            "returns spurious eigenvalues; solved via numpy-driver Cholesky "
            "congruence transform + full-spectrum ?syevd, self-tested to machine "
            "precision."
        ),
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict_doc, fh, indent=2)

    print(json.dumps({
        "verdict": verdict,
        "P_cr_fem_N": p_cr,
        "ref_N": ref_val,
        "rel_error": rel_err,
        "rel_tol": rel_tol,
        "finite_exact_N": p_fin,
        "m_star": m_star,
        "mode_corr": mode_corr,
        "runtime_s": results["runtime_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
