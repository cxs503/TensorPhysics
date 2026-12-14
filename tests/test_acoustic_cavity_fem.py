"""Unit tests for tensorphysics.acoustic_cavity_fem (hex8 pressure FEM)."""

from __future__ import annotations

import numpy as np

from tensorphysics.acoustic_cavity_fem import (
    assemble_acoustic_hex8,
    exact_cavity_frequency,
    exact_cavity_modes,
    solve_acoustic_cavity,
)
from tensorphysics.solid_fem.mesh import box_mesh

LX, LY, LZ = 1.0, 0.5, 0.25
C = 343.0


def test_exact_cavity_frequency_closed_form():
    assert abs(exact_cavity_frequency(C, 1, 0, 0, LX, LY, LZ) - 171.5) < 1e-12
    assert abs(exact_cavity_frequency(C, 0, 1, 0, LX, LY, LZ) - 343.0) < 1e-12
    assert abs(exact_cavity_frequency(C, 0, 0, 1, LX, LY, LZ) - 686.0) < 1e-12
    assert (
        abs(exact_cavity_frequency(C, 1, 1, 0, LX, LY, LZ) - 171.5 * np.sqrt(5))
        < 1e-10
    )
    assert (
        abs(exact_cavity_frequency(C, 1, 0, 1, LX, LY, LZ) - 171.5 * np.sqrt(17))
        < 1e-10
    )


def test_exact_cavity_modes_ranking_and_degeneracy():
    modes = exact_cavity_modes(C, LX, LY, LZ, 6)
    freqs = [m["frequency_hz"] for m in modes]
    assert abs(freqs[0] - 171.5) < 1e-9
    # (0,1,0) and (2,0,0) are degenerate at 343 Hz for Lx = 2 Ly
    assert abs(freqs[1] - 343.0) < 1e-9 and abs(freqs[2] - 343.0) < 1e-9
    assert abs(freqs[3] - 171.5 * np.sqrt(5)) < 1e-9  # (1,1,0)
    assert abs(freqs[4] - 171.5 * np.sqrt(8)) < 1e-9  # (2,1,0) = 485.075 Hz
    # (0,0,1) = 686 Hz is NOT among the five lowest modes of this cavity
    assert all(f < 686.0 for f in freqs[:5])


def test_assembly_volume_and_nullspace():
    mesh = box_mesh(dims=(4, 2, 1), lengths=(LX, LY, LZ), element="hex8")
    K, M = assemble_acoustic_hex8(mesh)
    ones = np.ones(mesh.n_nodes)
    # consistent mass integral of 1 gives the cavity volume exactly
    vol = float(ones @ (M @ ones))
    assert abs(vol - LX * LY * LZ) < 1e-12
    # rigid-wall (Neumann) stiffness has the constant field in its nullspace
    k_ones = K @ ones
    assert np.max(np.abs(k_ones)) < 1e-10
    # mass matrix symmetric positive definite
    assert abs(M - M.T).max() < 1e-12
    assert np.all(np.linalg.eigvalsh(M.toarray()) > 0.0)


def test_solve_fundamental_mode_and_static_filter():
    res = solve_acoustic_cavity(LX, LY, LZ, C, n_elem=(10, 5, 2), n_modes=3)
    assert res["n_static_modes"] == 1
    assert res["static_frequency_hz"] < 1e-6
    f1 = res["frequencies_hz"][0]
    assert abs(f1 - 171.5) / 171.5 < 0.005  # 10x5x2 -> ~0.41% dispersion error
    assert res["mode_indices"][0] == [1, 0, 0]
    assert abs(res["volume_m3"] - LX * LY * LZ) < 1e-12


def test_mesh_convergence_in_plane_mode():
    coarse = solve_acoustic_cavity(LX, LY, LZ, C, n_elem=(10, 5, 2), n_modes=2)
    fine = solve_acoustic_cavity(LX, LY, LZ, C, n_elem=(20, 10, 4), n_modes=2)
    err_c = abs(coarse["frequencies_hz"][0] - 171.5) / 171.5
    err_f = abs(fine["frequencies_hz"][0] - 171.5) / 171.5
    assert err_f < err_c
    assert err_f < 0.002
    # z-mode (0,0,1) needs enough elements across Lz; 20x10x4 -> ~2.6% error
    r4 = solve_acoustic_cavity(LX, LY, LZ, C, n_elem=(20, 10, 4), n_modes=11)
    f001 = [
        f
        for f, idx in zip(r4["frequencies_hz"], r4["mode_indices"])
        if idx == [0, 0, 1]
    ]
    assert f001, "f_001 must be recovered at 20x10x4 (11th eigenmode)"
    assert 0.01 < abs(f001[0] - 686.0) / 686.0 < 0.05


def test_through_thickness_mode_resolution_regression():
    """Regression (m32256): p=1 through-thickness mode must be <1% with nz=8.

    Round-1 (m32243) FAILed at the 20x10x4 mesh: nz=4 across Lz=0.25 m gives
    k_z h_z = pi/4 and a linear-hex8 dispersion error of 2.59% on f_001
    (and 2.44% on f_101), both above rel_tol=1%.  Refining nz to 8
    (k_z h_z = pi/8) brings the p=1 modes below 1% -- this test would fail
    if the mesh were left at nz=4.
    """
    res = solve_acoustic_cavity(LX, LY, LZ, C, n_elem=(20, 10, 8), n_modes=14)
    f001 = [
        f for f, idx in zip(res["frequencies_hz"], res["mode_indices"])
        if idx == [0, 0, 1]
    ]
    f101 = [
        f for f, idx in zip(res["frequencies_hz"], res["mode_indices"])
        if idx == [1, 0, 1]
    ]
    assert f001 and f101, "p=1 modes must be recovered at 20x10x8"
    assert abs(f001[0] - 686.0) / 686.0 < 0.01
    assert abs(f101[0] - 707.1126147934287) / 707.1126147934287 < 0.01
    # sanity: the coarse 20x10x4 mesh is still under-resolved (documents the
    # round-1 failure mode; would be >1% if used as the pass criterion)
    r4 = solve_acoustic_cavity(LX, LY, LZ, C, n_elem=(20, 10, 4), n_modes=14)
    f001_4 = [
        f for f, idx in zip(r4["frequencies_hz"], r4["mode_indices"])
        if idx == [0, 0, 1]
    ]
    assert f001_4
    assert abs(f001_4[0] - 686.0) / 686.0 > 0.01
