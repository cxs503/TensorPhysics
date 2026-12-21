"""FEM classical structural verification suite — machine 裁定 tests.

Three analytical-anchor families (node P147-W2-N02-FEM-STRUCTURAL):

(a) Euler-Bernoulli cantilever beam: end point load + UDL, tip deflection and
    rotation vs closed form; O(h^2) convergence of the bending-moment L2 norm.
(b) Kirchhoff simply-supported square plate: uniform load, centre deflection
    vs the Navier double-series exact solution.
(c) Cylindrical shell axial-compression buckling: semi-analytical mixed
    finite element (cubic Hermite w/Phi strip, circumferential ring of
    n_circ_elements element nodes) vs the classical Timoshenko-Gere formula
    sigma_cr = E / sqrt(3 (1 - nu^2)) * t / R.

Negative control: removing the supports leaves rigid-body modes, so the
stiffness matrix is singular (condition number >> 1e14) for all three families.

Acceptance criteria:
    C1  Cantilever tip deflection error <= 1 %   (>= 8 elements)
    C2  Convergence order log-log slope 1.9-2.1  (bending-moment L2 norm, UDL)
    C3  Plate centre deflection error <= 2 %     (16 x 16 mesh)
    C4  Shell FEM buckling stress error <= 5 %   (>= 64 circumferential elements)
    C5  No-BC condition number > 1e14            (beam, plate, shell)
"""

from __future__ import annotations

import json
import math
from typing import Dict, List

import numpy as np
import pytest

from tensorphysics.fem_classical import (
    EulerBernoulliBeam2D,
    KirchhoffPlateSSSS,
    CylindricalShellBuckling,
    cantilever_tip_deflection_point_load,
    cantilever_tip_rotation_point_load,
    cantilever_tip_deflection_udl,
    cantilever_tip_rotation_udl,
    navier_square_plate_center_deflection,
    classical_cylindrical_shell_buckling_stress,
)

# ---------------------------------------------------------------------------
# Shared parameters (SI units)
# ---------------------------------------------------------------------------
# Beam
BEAM_L = 2.0          # m
BEAM_b = 0.05         # m (width)
BEAM_h = 0.01         # m (height)
BEAM_I = BEAM_b * BEAM_h ** 3 / 12.0  # m^4
BEAM_E = 2.06e11      # Pa (steel)
BEAM_P = 1000.0       # N (point load)
BEAM_q = 500.0        # N/m (UDL)

# Plate
PLATE_a = 1.0         # m (square)
PLATE_t = 0.01        # m
PLATE_E = 2.06e11     # Pa
PLATE_nu = 0.3
PLATE_q = 1.0e4       # Pa

# Shell
SHELL_R = 0.5         # m
SHELL_L = 2.0         # m
SHELL_t = 0.002       # m
SHELL_E = 2.06e11     # Pa
SHELL_nu = 0.3
SHELL_N_THETA = 64    # circumferential elements (criterion C4: >= 64)
SHELL_N_AXIAL = 32    # axial elements

# Criterion thresholds
C1_TOL = 0.01
C2_SLOPE_RANGE = (1.9, 2.1)
C3_TOL = 0.02
C4_TOL = 0.05
C5_COND_MIN = 1e14


def _beam_moment_l2_error(beam, u, q):
    """L2 norm of the bending-moment error for the UDL case."""
    L_e = beam.le
    err_sq = 0.0
    gp = np.array([0.5 - np.sqrt(3 / 5) / 2, 0.5, 0.5 + np.sqrt(3 / 5) / 2])
    gw = np.array([5 / 18, 8 / 18, 5 / 18])
    for e in range(beam.n_elem):
        x0 = e * L_e
        w0 = u[2 * e]
        theta0 = u[2 * e + 1]
        w1 = u[2 * e + 2]
        theta1 = u[2 * e + 3]
        # w'' at the element ends (cubic Hermite)
        w_pp_0 = 6 * (w1 - w0) / L_e ** 2 - 2 * (2 * theta0 + theta1) / L_e
        w_pp_1 = 6 * (w0 - w1) / L_e ** 2 + 2 * (theta0 + 2 * theta1) / L_e
        for i in range(3):
            xi = gp[i]
            x = x0 + xi * L_e
            w_pp = w_pp_0 + (w_pp_1 - w_pp_0) * xi
            M_fem = beam.E * beam.I * w_pp
            M_ex = q * (beam.L - x) ** 2 / 2
            err_sq += gw[i] * L_e * (M_fem - M_ex) ** 2
    return float(np.sqrt(err_sq))


# ---------------------------------------------------------------------------
# (a) Euler-Bernoulli cantilever beam
# ---------------------------------------------------------------------------
class TestCantileverBeam:
    """Euler-Bernoulli cantilever: point load + UDL, convergence order (C1,C2)."""

    @pytest.mark.parametrize("n_elem", [4, 8, 16, 32])
    def test_tip_deflection_point_load(self, n_elem: int):
        beam = EulerBernoulliBeam2D(BEAM_L, BEAM_E, BEAM_I, n_elem)
        u = beam.solve_point_load(BEAM_P)
        w_fem = beam.tip_deflection(u)
        w_ref = cantilever_tip_deflection_point_load(BEAM_P, BEAM_L, BEAM_E, BEAM_I)
        err = abs(w_fem / w_ref - 1.0)
        if n_elem >= 8:
            assert err <= C1_TOL, f"n={n_elem}: error={err:.4e} > 1%"

    @pytest.mark.parametrize("n_elem", [4, 8, 16, 32])
    def test_tip_deflection_udl(self, n_elem: int):
        beam = EulerBernoulliBeam2D(BEAM_L, BEAM_E, BEAM_I, n_elem)
        u = beam.solve_udl(BEAM_q)
        w_fem = beam.tip_deflection(u)
        w_ref = cantilever_tip_deflection_udl(BEAM_q, BEAM_L, BEAM_E, BEAM_I)
        err = abs(w_fem / w_ref - 1.0)
        if n_elem >= 8:
            assert err <= C1_TOL, f"n={n_elem}: error={err:.4e} > 1%"

    def test_tip_rotation(self):
        beam = EulerBernoulliBeam2D(BEAM_L, BEAM_E, BEAM_I, 16)
        u_pl = beam.solve_point_load(BEAM_P)
        th_ref = cantilever_tip_rotation_point_load(BEAM_P, BEAM_L, BEAM_E, BEAM_I)
        assert abs(beam.tip_rotation(u_pl) / th_ref - 1.0) <= C1_TOL

        u_udl = beam.solve_udl(BEAM_q)
        th_ref_u = cantilever_tip_rotation_udl(BEAM_q, BEAM_L, BEAM_E, BEAM_I)
        assert abs(beam.tip_rotation(u_udl) / th_ref_u - 1.0) <= C1_TOL

    def test_convergence_order_c2(self):
        """C2: bending-moment L2 norm converges at O(h^2)."""
        n_elems = [4, 8, 16, 32, 64]
        errors = []
        for n in n_elems:
            b = EulerBernoulliBeam2D(BEAM_L, BEAM_E, BEAM_I, n)
            u = b.solve_udl(BEAM_q)
            errors.append(_beam_moment_l2_error(b, u, BEAM_q))
        h = np.array([BEAM_L / n for n in n_elems])
        slope = float(np.polyfit(np.log(h), np.log(errors), 1)[0])
        lo, hi = C2_SLOPE_RANGE
        assert lo <= slope <= hi, f"slope={slope:.4f} outside [{lo}, {hi}]"
        # errors must be strictly decreasing
        assert all(errors[i] > errors[i + 1] for i in range(len(errors) - 1))


# ---------------------------------------------------------------------------
# (b) Kirchhoff simply-supported square plate (Navier anchor)
# ---------------------------------------------------------------------------
class TestKirchhoffPlate:
    """Simply-supported square plate under uniform pressure vs Navier series."""

    def test_navier_reference_value(self):
        """Navier series must reproduce the tabulated 0.00406 q a^4 / D."""
        ref = navier_square_plate_center_deflection(
            PLATE_a, PLATE_t, PLATE_E, PLATE_nu, PLATE_q, n_terms=41
        )
        D = PLATE_E * PLATE_t ** 3 / (12.0 * (1.0 - PLATE_nu ** 2))
        approx = 0.00406235 * PLATE_q * PLATE_a ** 4 / D
        assert abs(ref / approx - 1.0) < 5e-4

    def test_center_deflection_c3(self):
        """C3: 16 x 16 mesh centre deflection within 2 % of the Navier value."""
        plate = KirchhoffPlateSSSS(PLATE_a, PLATE_t, PLATE_E, PLATE_nu, 16)
        w_fem = plate.center_deflection(PLATE_q)
        w_ref = plate.navier_reference(PLATE_q)
        err = abs(w_fem / w_ref - 1.0)
        assert err <= C3_TOL, f"16x16 plate error {err:.4%} > 2%"
        assert w_fem < w_ref        # conforming displacement FE: upper bound

    def test_mesh_convergence(self):
        """Deflection error must decrease monotonically under refinement."""
        errs = []
        for n in (8, 16, 24, 32):
            plate = KirchhoffPlateSSSS(PLATE_a, PLATE_t, PLATE_E, PLATE_nu, n)
            ref = plate.navier_reference(PLATE_q)
            errs.append(abs(plate.center_deflection(PLATE_q) / ref - 1.0))
        assert errs[1] < errs[0] and errs[2] < errs[1] and errs[3] < errs[2]
        assert errs[3] <= 0.01

    def test_deflection_field_shape_and_peak(self):
        plate = KirchhoffPlateSSSS(PLATE_a, PLATE_t, PLATE_E, PLATE_nu, 16)
        f = plate.deflection_field(PLATE_q)
        w = f["w"]
        assert w.shape == (17, 17)
        # the maximum deflection of an SSSS plate sits at the centre
        assert np.unravel_index(np.argmax(np.abs(w)), w.shape) == (8, 8)


# ---------------------------------------------------------------------------
# (c) Cylindrical shell axial-compression buckling
# ---------------------------------------------------------------------------
def _shell(n_axial: int = SHELL_N_AXIAL, n_theta: int = SHELL_N_THETA
           ) -> CylindricalShellBuckling:
    return CylindricalShellBuckling(
        SHELL_R, SHELL_L, SHELL_t, SHELL_E, SHELL_nu,
        n_axial=n_axial, n_circ=100, n_circ_elements=n_theta,
    )


class TestCylindricalShellBuckling:
    """Cylindrical shell buckling: closed form + semi-analytical FEM."""

    def test_classical_formula(self):
        sigma_cr = classical_cylindrical_shell_buckling_stress(
            SHELL_E, SHELL_nu, SHELL_t, SHELL_R
        )
        expected = SHELL_E / math.sqrt(3.0 * (1.0 - SHELL_nu ** 2)) * SHELL_t / SHELL_R
        assert abs(sigma_cr - expected) < 1e-12 * expected

    def test_donnell_membrane_stiffness_is_et(self):
        """Regression: the Donnell membrane term carries C = E t (not E t/(1-nu^2))."""
        shell = _shell()
        assert shell.C == pytest.approx(SHELL_E * SHELL_t, rel=1e-14)

    def test_donnell_closed_form_matches_classical(self):
        """Minimising the corrected Donnell form over (m, n) recovers sigma_cr."""
        shell = _shell()
        res = shell.analytical_min_buckling(m_max=60)
        sigma_classical = shell.classical_buckling_stress()
        err = abs(res["sigma_cr"] / sigma_classical - 1.0)
        assert err < 1e-4, f"Donnell min vs classical = {err:.3e}"

    @pytest.mark.parametrize("n", [2, 5, 11, 14])
    def test_fem_mode_matches_donnell_for_mode(self, n: int):
        """The mixed (w, Phi) strip FEM reproduces the Donnell mode (m, n) load."""
        shell = _shell()
        fem = shell.fem_mode_buckling(n)
        analytic = min(shell.analytical_Ncr_for_mode(m, n) for m in range(1, 200))
        assert abs(fem["N_cr"] / analytic - 1.0) < 5e-3

    def test_fem_buckling_c4(self):
        """C4: FEM critical stress within 5 % of the classical formula,
        using a circumferential ring of 64 elements."""
        shell = _shell(n_axial=SHELL_N_AXIAL, n_theta=SHELL_N_THETA)
        res = shell.fem_buckling_analysis()
        sigma_classical = shell.classical_buckling_stress()
        err = abs(res["sigma_cr"] / sigma_classical - 1.0)
        assert err <= C4_TOL, f"shell FEM error {err:.4%} > 5%"
        assert res["n_theta_elements"] >= 64
        assert res["critical_wave_resolved"] is True
        assert res["n_crit"] < res["nyquist_n"]

    def test_circumferential_resolution_independent_of_ring_size(self):
        """With 64 elements the critical wave number is resolved: refining the
        ring (64 -> 128 -> 256 elements) leaves sigma_cr unchanged."""
        sigmas = [_shell(n_theta=nth).fem_buckling_analysis()["sigma_cr"]
                  for nth in (64, 128, 256)]
        spread = (max(sigmas) - min(sigmas)) / np.mean(sigmas)
        assert spread < 1e-9, f"ring-size spread {spread:.3e}"

    def test_axial_convergence(self):
        """The FEM buckling load converges from above as the axial mesh refines."""
        classical = _shell().classical_buckling_stress()
        errs = []
        for n_ax in (8, 16, 32):
            res = _shell(n_axial=n_ax).fem_buckling_analysis()
            errs.append(abs(res["sigma_cr"] / classical - 1.0))
        assert all(e <= C4_TOL for e in errs)
        assert errs[-1] <= errs[0]

    def test_buckling_analysis_api(self):
        """Legacy buckling_analysis() now uses the corrected mixed FEM."""
        res = _shell().buckling_analysis()
        classical = _shell().classical_buckling_stress()
        assert abs(res["sigma_cr"] / classical - 1.0) <= C4_TOL
        assert res["n_crit"] > 0 and res["lam_cr"] == pytest.approx(
            res["sigma_cr"] * SHELL_t, rel=1e-12)


# ---------------------------------------------------------------------------
# (d) Negative control: no BCs -> singular stiffness (C5)
# ---------------------------------------------------------------------------
class TestNegativeControl:
    """C5: removing the supports must produce a singular stiffness matrix."""

    def test_beam_no_bc_singular(self):
        beam = EulerBernoulliBeam2D(BEAM_L, BEAM_E, BEAM_I, 8)
        cond = beam.condition_number_no_bc()
        assert cond > C5_COND_MIN, f"beam no-BC cond = {cond:.3e}"

    def test_plate_no_bc_singular(self):
        plate = KirchhoffPlateSSSS(PLATE_a, PLATE_t, PLATE_E, PLATE_nu, 4)
        cond = plate.condition_number_no_bc()
        assert cond > C5_COND_MIN, f"plate no-BC cond = {cond:.3e}"

    def test_shell_no_bc_singular(self):
        shell = CylindricalShellBuckling(
            SHELL_R, SHELL_L, SHELL_t, SHELL_E, SHELL_nu,
            n_axial=8, n_circ=100, n_circ_elements=64,
        )
        cond = shell.condition_number_no_bc()
        assert cond > C5_COND_MIN, f"shell no-BC cond = {cond:.3e}"


# ---------------------------------------------------------------------------
# Results collector for report JSON / benchmark artifacts
# ---------------------------------------------------------------------------
def collect_verification_results() -> Dict:
    """Run all five acceptance cases and collect machine-checked numbers."""
    results: Dict = {
        "campaign": "P147-W2-N02-FEM-STRUCTURAL",
        "mission_id": 34216,
        "criteria": {},
    }

    # --- C1: beam tip deflection / rotation, 8 elements ---
    beam8 = EulerBernoulliBeam2D(BEAM_L, BEAM_E, BEAM_I, 8)
    u_pl = beam8.solve_point_load(BEAM_P)
    w_fem_pl = beam8.tip_deflection(u_pl)
    w_ref_pl = cantilever_tip_deflection_point_load(BEAM_P, BEAM_L, BEAM_E, BEAM_I)
    th_fem_pl = beam8.tip_rotation(u_pl)
    th_ref_pl = cantilever_tip_rotation_point_load(BEAM_P, BEAM_L, BEAM_E, BEAM_I)
    results["criteria"]["C1_point_load"] = {
        "n_elem": 8,
        "w_fem_m": float(w_fem_pl),
        "w_ref_m": float(w_ref_pl),
        "error_pct": float(abs(w_fem_pl / w_ref_pl - 1.0) * 100),
        "rotation_error_pct": float(abs(th_fem_pl / th_ref_pl - 1.0) * 100),
        "tol_pct": 1.0,
        "pass": bool(abs(w_fem_pl / w_ref_pl - 1.0) <= C1_TOL),
    }

    u_udl = beam8.solve_udl(BEAM_q)
    w_fem_udl = beam8.tip_deflection(u_udl)
    w_ref_udl = cantilever_tip_deflection_udl(BEAM_q, BEAM_L, BEAM_E, BEAM_I)
    results["criteria"]["C1_udl"] = {
        "n_elem": 8,
        "w_fem_m": float(w_fem_udl),
        "w_ref_m": float(w_ref_udl),
        "error_pct": float(abs(w_fem_udl / w_ref_udl - 1.0) * 100),
        "tol_pct": 1.0,
        "pass": bool(abs(w_fem_udl / w_ref_udl - 1.0) <= C1_TOL),
    }

    # --- C2: convergence order of the bending-moment L2 norm ---
    n_elems = [4, 8, 16, 32, 64]
    errs_m: List[float] = []
    for n in n_elems:
        b = EulerBernoulliBeam2D(BEAM_L, BEAM_E, BEAM_I, n)
        u = b.solve_udl(BEAM_q)
        errs_m.append(_beam_moment_l2_error(b, u, BEAM_q))
    h_vals = [BEAM_L / n for n in n_elems]
    slope = float(np.polyfit(np.log(h_vals), np.log(errs_m), 1)[0])
    results["criteria"]["C2_convergence"] = {
        "n_elem": n_elems,
        "moment_l2_error": [float(e) for e in errs_m],
        "loglog_slope": slope,
        "slope_range": list(C2_SLOPE_RANGE),
        "pass": bool(C2_SLOPE_RANGE[0] <= slope <= C2_SLOPE_RANGE[1]),
    }

    # --- C3: plate centre deflection on a 16 x 16 mesh ---
    plate16 = KirchhoffPlateSSSS(PLATE_a, PLATE_t, PLATE_E, PLATE_nu, 16)
    w_fem_plate = plate16.center_deflection(PLATE_q)
    w_ref_plate = plate16.navier_reference(PLATE_q)
    results["criteria"]["C3_plate"] = {
        "n_elem_per_side": 16,
        "w_fem_m": float(w_fem_plate),
        "w_ref_navier_m": float(w_ref_plate),
        "error_pct": float(abs(w_fem_plate / w_ref_plate - 1.0) * 100),
        "tol_pct": 2.0,
        "pass": bool(abs(w_fem_plate / w_ref_plate - 1.0) <= C3_TOL),
    }

    # --- C4: cylindrical shell FEM buckling vs classical formula ---
    shell = _shell(n_axial=SHELL_N_AXIAL, n_theta=SHELL_N_THETA)
    shell_res = shell.fem_buckling_analysis()
    sigma_classical = shell.classical_buckling_stress()
    err_shell = abs(shell_res["sigma_cr"] / sigma_classical - 1.0)
    analytic_min = shell.analytical_min_buckling(m_max=60)
    ring_sizes = {str(nth): _shell(n_theta=nth).fem_buckling_analysis()["sigma_cr"]
                  for nth in (64, 128, 256)}
    results["criteria"]["C4_shell_buckling"] = {
        "n_axial": SHELL_N_AXIAL,
        "n_theta_elements": shell_res["n_theta_elements"],
        "nyquist_n": shell_res["nyquist_n"],
        "sigma_classical_Pa": float(sigma_classical),
        "sigma_fem_Pa": float(shell_res["sigma_cr"]),
        "N_cr_fem_N_per_m": float(shell_res["N_cr"]),
        "n_crit": int(shell_res["n_crit"]),
        "m_crit_sign_count": int(shell_res["m_crit"]),
        "critical_wave_resolved": bool(shell_res["critical_wave_resolved"]),
        "sigma_donnell_closed_form_Pa": float(analytic_min["sigma_cr"]),
        "error_pct": float(err_shell * 100),
        "tol_pct": 5.0,
        "ring_size_sweep_Pa": ring_sizes,
        "pass": bool(err_shell <= C4_TOL and shell_res["n_theta_elements"] >= 64),
    }

    # --- C5: negative control, stiffness without BCs ---
    cond_beam = beam8.condition_number_no_bc()
    cond_plate = KirchhoffPlateSSSS(PLATE_a, PLATE_t, PLATE_E, PLATE_nu, 4
                                    ).condition_number_no_bc()
    cond_shell = _shell(n_axial=8).condition_number_no_bc()
    results["criteria"]["C5_negative_control"] = {
        "beam_cond": float(cond_beam),
        "plate_cond": float(cond_plate),
        "shell_cond": float(cond_shell),
        "cond_min": C5_COND_MIN,
        "pass": bool(cond_beam > C5_COND_MIN and cond_plate > C5_COND_MIN
                     and cond_shell > C5_COND_MIN),
    }

    results["all_pass"] = bool(all(
        c.get("pass", False) for c in results["criteria"].values()
    ))
    return results


if __name__ == "__main__":
    out = collect_verification_results()
    print(json.dumps(out, indent=2, default=float))
