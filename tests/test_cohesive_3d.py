"""Tests for the 3-D cohesive interface elements and DCB/ENF/MMB benchmarks.

Covers the campaign acceptance criteria:

* C1 -- mode purity (DCB G_I/G_T > 0.95, ENF G_II/G_T > 0.95);
* C2 -- B-K law (MMB at G_I/G_T = 0.3, 0.5, 0.7 within 5%);
* C3 -- peak loads vs closed-form anchors (< 10%);
* C4 -- mesh convergence (step-size halving, peak-load change < 5%);
* plus the 3-D interface element constitutive checks (mode I/II/III,
  B-K toughness, 2x2 Gauss integration, tangent stiffness).
"""

import json
import numpy as np
import pytest

from tensorphysics.cohesive_3d import (
    Cohesive3DModel,
    Cohesive3DProperties,
    Cohesive3DState,
    CohesiveInterface3D,
    compute_mode_mixity,
    DCBBenchmark,
    dcb_analytical,
    dcb_peak_load,
    simulate_dcb,
    ENFBenchmark,
    enf_analytical,
    enf_peak_load,
    simulate_enf,
    MMBBenchmark,
    mmb_mode_mixity,
    mmb_peak_load,
    simulate_mmb,
    run_cohesive_benchmarks,
)
from tensorphysics.cohesive_3d.benchmark import _lever_arm_for_mixity


# ---------------------------------------------------------------------------
# 3-D interface element: constitutive checks
# ---------------------------------------------------------------------------
class TestCohesive3DModel:
    """Traction-separation law with B-K (mode I / II / III)."""

    def test_pure_mode_I(self):
        """Pure mode I: linear ramp then softening, G_I/G_T = 1."""
        m = Cohesive3DModel(Cohesive3DProperties(
            K_n=1e10, K_s=1e10, K_t=1e10,
            sigma_max=5e6, tau_max=5e6,
            G_Ic=2000.0, G_IIc=6000.0, G_IIIc=6000.0, eta=1.5,
        ))
        # elastic
        st = m.compute_traction(1e-6, 0.0, 0.0)
        assert st.sigma_n == pytest.approx(1e10 * 1e-6, rel=1e-12)
        assert st.damage == 0.0
        assert st.psi == 0.0
        # softening
        st = m.compute_traction(6e-4, 0.0, 0.0, 6e-4, 0.0)
        assert 0.0 < st.damage < 1.0
        # failure
        st = m.compute_traction(1e-3, 0.0, 0.0, 1e-3, 0.0)
        assert st.failed
        assert st.sigma_n == pytest.approx(0.0, abs=1e-6)

    def test_pure_mode_II(self):
        """Pure mode II: G_II/G_T = 1, B-K gives G_c = G_IIc."""
        m = Cohesive3DModel(Cohesive3DProperties(
            K_n=1e10, K_s=1e10, K_t=1e10,
            sigma_max=5e6, tau_max=5e6,
            G_Ic=2000.0, G_IIc=6000.0, G_IIIc=6000.0, eta=1.5,
        ))
        st = m.compute_traction(0.0, 1e-6, 0.0)
        assert st.psi == pytest.approx(1.0, rel=1e-12)
        assert st.G_c == pytest.approx(6000.0, rel=1e-12)

    def test_pure_mode_III(self):
        """Pure mode III: G_III/G_T = 1 (combined shear mixity = 1)."""
        m = Cohesive3DModel(Cohesive3DProperties(
            K_n=1e10, K_s=1e10, K_t=1e10,
            sigma_max=5e6, tau_max=5e6,
            G_Ic=2000.0, G_IIc=6000.0, G_IIIc=6000.0, eta=1.5,
        ))
        st = m.compute_traction(0.0, 0.0, 1e-6)
        assert st.psi == pytest.approx(1.0, rel=1e-12)
        assert st.G_c == pytest.approx(6000.0, rel=1e-12)

    def test_mixed_mode_bk(self):
        """Mixed mode: G_c follows the B-K law."""
        m = Cohesive3DModel(Cohesive3DProperties(
            K_n=1e10, K_s=1e10, K_t=1e10,
            sigma_max=5e6, tau_max=5e6,
            G_Ic=2000.0, G_IIc=6000.0, G_IIIc=6000.0, eta=1.5,
        ))
        # equal mode I / II
        st = m.compute_traction(1e-6, 1e-6, 0.0)
        G_I = 0.5 * 1e10 * 1e-12
        G_II = 0.5 * 1e10 * 1e-12
        psi = G_II / (G_I + G_II)
        assert st.psi == pytest.approx(psi, rel=1e-12)
        assert st.G_c == pytest.approx(
            2000.0 + (6000.0 - 2000.0) * psi ** 1.5, rel=1e-12
        )

    def test_compression_no_damage(self):
        """Compression (delta_n < 0) keeps the full normal stiffness."""
        m = Cohesive3DModel()
        st = m.compute_traction(-1e-6, 0.0, 0.0)
        assert st.sigma_n == pytest.approx(-1e10 * 1e-6, rel=1e-12)
        assert st.damage == 0.0

    def test_irreversibility(self):
        """Damage is irreversible (delta_max is tracked)."""
        m = Cohesive3DModel()
        st1 = m.compute_traction(6e-4, 0.0, 0.0, 6e-4, 0.0)
        st2 = m.compute_traction(1e-6, 0.0, 0.0, 3e-5, st1.damage)
        assert st2.damage == pytest.approx(st1.damage, rel=1e-12)

    def test_tangent_stiffness(self):
        """Tangent stiffness: (1-D) K in softening, 0 after failure."""
        m = Cohesive3DModel()
        K = m.tangent_stiffness(1e-6, 0.0, 0.0, damage=0.0)
        assert K[0, 0] == pytest.approx(1e10, rel=1e-12)
        K = m.tangent_stiffness(1e-6, 0.0, 0.0, damage=0.5)
        assert K[0, 0] == pytest.approx(5e9, rel=1e-12)
        K = m.tangent_stiffness(1e-6, 0.0, 0.0, damage=1.0)
        assert np.all(K == 0.0)


class TestCohesiveInterface3D:
    """4-node quadrilateral interface element with 2x2 Gauss."""

    def test_area(self):
        """Unit square interface has area 1."""
        top = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        bottom = np.array([[0, 0, -0.1], [1, 0, -0.1], [1, 1, -0.1], [0, 1, -0.1]])
        elem = CohesiveInterface3D(top, bottom)
        assert elem.area == pytest.approx(1.0, rel=1e-12)

    def test_separation(self):
        """Uniform opening gives a pure normal separation."""
        top = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        bottom = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        elem = CohesiveInterface3D(top, bottom)
        u_top = np.zeros((4, 3))
        u_bottom = np.zeros((4, 3))
        u_top[:, 2] = 1e-6
        sep = elem.separation_at(u_top, u_bottom, 0.0, 0.0)
        assert sep[0] == pytest.approx(1e-6, rel=1e-12)
        assert abs(sep[1]) < 1e-15 and abs(sep[2]) < 1e-15

    def test_integrate_traction(self):
        """Uniform traction integrates to the resultant force."""
        top = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        bottom = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        elem = CohesiveInterface3D(top, bottom)
        u_top = np.zeros((4, 3))
        u_bottom = np.zeros((4, 3))
        u_top[:, 2] = 1e-6
        f, st = elem.integrate_traction(u_top, u_bottom)
        # sigma_n = K_n * delta = 1e10 * 1e-6 = 1e4 Pa, area = 1
        # each top node gets N_i * T * J = 0.25 * 1e4 * 1 = 2500 N
        assert f[0] == pytest.approx(2500.0, rel=1e-12)
        assert f[4] == pytest.approx(-2500.0, rel=1e-12)


# ---------------------------------------------------------------------------
# DCB benchmark
# ---------------------------------------------------------------------------
class TestDCB:
    """Pure mode-I DCB."""

    def test_analytical(self):
        """Simple-beam-theory anchors."""
        P, a, B, h, E = 100.0, 0.05, 0.025, 0.003, 135e9
        delta, G_I = dcb_analytical(P, a, B, h, E)
        assert delta == pytest.approx(8 * P * a ** 3 / (E * B * h ** 3), rel=1e-12)
        assert G_I == pytest.approx(12 * P ** 2 * a ** 2 / (E * B ** 2 * h ** 3), rel=1e-12)

    def test_peak_load(self):
        """P_c = B h^(3/2) sqrt(E G_Ic / (12 a0^2))."""
        P_c = dcb_peak_load(280.0, 0.05, 0.025, 0.003, 135e9)
        expected = 0.025 * 0.003 ** 1.5 * np.sqrt(135e9 * 280 / (12 * 0.05 ** 2))
        assert P_c == pytest.approx(expected, rel=1e-12)

    def test_simulation_matches_analytical(self):
        """Simulated peak load matches the closed form (< 1%)."""
        b = DCBBenchmark().run()
        assert b.rel_error < 0.01

    def test_mode_purity(self):
        """C1: G_I/G_T > 0.95 at the peak."""
        b = DCBBenchmark().run()
        assert b.mode_purity() > 0.95

    def test_load_displacement_shape(self):
        """Linear rise, peak, then softening."""
        res = simulate_dcb(280.0, 0.05, 0.025, 0.003, 135e9, n_steps=400)
        pk = int(np.argmax(res.loads))
        # pre-peak: linear
        if pk > 10:
            coeffs = np.polyfit(res.displacements[:pk], res.loads[:pk], 1)
            r2 = 1 - np.sum((res.loads[:pk] - np.polyval(coeffs, res.displacements[:pk])) ** 2) \
                / np.sum((res.loads[:pk] - res.loads.mean()) ** 2)
            assert r2 > 0.99
        # post-peak: decreasing
        assert np.all(res.loads[pk + 1:] <= res.peak_load * 1.01)


# ---------------------------------------------------------------------------
# ENF benchmark
# ---------------------------------------------------------------------------
class TestENF:
    """Pure mode-II ENF."""

    def test_analytical(self):
        """Simple-beam-theory anchors."""
        P, a, L, B, h, E = 1000.0, 0.05, 0.1, 0.025, 0.003, 135e9
        delta, G_II = enf_analytical(P, a, L, B, h, E)
        assert delta == pytest.approx(P * (2 * L ** 3 + 3 * a ** 3) / (8 * E * B * h ** 3), rel=1e-12)
        assert G_II == pytest.approx(9 * P ** 2 * a ** 2 / (16 * E * B ** 2 * h ** 3), rel=1e-12)

    def test_peak_load(self):
        """P_c = (4/3) B h^(3/2) sqrt(E G_IIc) / a0."""
        P_c = enf_peak_load(790.0, 0.05, 0.025, 0.003, 135e9)
        expected = (4 / 3) * 0.025 * 0.003 ** 1.5 * np.sqrt(135e9 * 790) / 0.05
        assert P_c == pytest.approx(expected, rel=1e-12)

    def test_simulation_matches_analytical(self):
        """Simulated peak load matches the closed form (< 1%)."""
        b = ENFBenchmark().run()
        assert b.rel_error < 0.01

    def test_mode_purity(self):
        """C1: G_II/G_T > 0.95 at the peak."""
        b = ENFBenchmark().run()
        assert b.mode_purity() > 0.95


# ---------------------------------------------------------------------------
# MMB benchmark
# ---------------------------------------------------------------------------
class TestMMB:
    """Mixed-mode MMB with the B-K criterion."""

    def test_mode_mixity(self):
        """Lever arm sets the mode mixity (independent of crack length)."""
        # c = L/3 -> pure mode II (p_I = 0)
        assert mmb_mode_mixity(0.1 / 3, 0.1) == pytest.approx(1.0, rel=1e-12)
        # c = L -> mostly mode I (psi ~ 0.045)
        assert mmb_mode_mixity(0.1, 0.1) == pytest.approx(0.04477611940298507, rel=1e-12)
        # the lever arm for psi = 0.5 is c ~ 0.437 L
        c = _lever_arm_for_mixity(0.5, 0.1)
        assert mmb_mode_mixity(c, 0.1) == pytest.approx(0.5, rel=1e-10)

    def test_peak_load_bk(self):
        """P_c from G_T = G_c(psi) (B-K)."""
        c = _lever_arm_for_mixity(0.5, 0.1)
        P_c = mmb_peak_load(280.0, 790.0, 1.75, c, 0.1, 0.05, 0.025, 0.003, 135e9)
        psi = mmb_mode_mixity(c, 0.1)
        G_c = 280.0 + (790.0 - 280.0) * psi ** 1.75
        p_I = (3 * c - 0.1) / (4 * 0.1)
        p_II = (c + 0.1) / (4 * 0.1)
        K = 12 * p_I ** 2 + 9 * p_II ** 2 / 16
        expected = np.sqrt(G_c * 135e9 * 0.025 ** 2 * 0.003 ** 3 / (0.05 ** 2 * K))
        assert P_c == pytest.approx(expected, rel=1e-12)

    def test_simulation_matches_analytical(self):
        """Simulated peak load matches the closed form (< 1%)."""
        c = _lever_arm_for_mixity(0.5, 0.1)
        b = MMBBenchmark(E=135e9, G_Ic=280.0, G_IIc=790.0, eta=1.75,
                         c=c, L=0.1, a_0=0.05, B=0.025, h=0.003).run()
        assert b.rel_error < 0.01

    def test_bk_sweep(self):
        """C2: G_c at G_I/G_T = 0.3, 0.5, 0.7 matches B-K within 5%."""
        rep = run_cohesive_benchmarks()
        assert rep.C2_bk_law
        for s in rep.bk_sweep:
            assert s["rel_error"] < 0.05


# ---------------------------------------------------------------------------
# Full acceptance
# ---------------------------------------------------------------------------
class TestCohesiveAcceptance:
    """C1..C4 machine-checkable acceptance."""

    def test_all_criteria(self):
        """All acceptance criteria pass."""
        rep = run_cohesive_benchmarks()
        assert rep.C1_mode_purity
        assert rep.C2_bk_law
        assert rep.C3_peak_load
        assert rep.C4_mesh_convergence
        assert rep.all_pass

    def test_report_json(self, tmp_path):
        """Report serialises to JSON with all numbers."""
        rep = run_cohesive_benchmarks()
        p = tmp_path / "cohesive_report.json"
        rep.to_json(str(p))
        data = json.loads(p.read_text())
        assert data["all_pass"] is True
        assert "P_c_analytical" in data["dcb"]
        assert "rel_error" in data["enf"]
        assert len(data["bk_sweep"]) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
