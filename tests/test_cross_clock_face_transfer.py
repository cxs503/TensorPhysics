"""Space-time transfer of integrated fluxes at a stationary line interface."""
import numpy as np
import pytest

from tensorphysics.cross_clock import (
    ContractError,
    SolverClock,
    conservative_face_regrid,
    conservative_regrid,
)
from tensorphysics.interface_conservation import D2Q9, StaggeredFVM, lattice_scales


def test_nonmatching_time_and_face_partitions_split_signed_integrals():
    # Half of source interval 2 joins interval 1. Half of face 1 joins face 2.
    q = np.array([[4, -2], [8, 6]])
    result = conservative_face_regrid([0, 1, 3], [0, 2, 3], q, [0, 2, 3], [0, 1, 3])
    np.testing.assert_array_equal(result, [[4, 5], [2, 5]])


def test_constant_density_on_nonuniform_partitions_preserves_each_component():
    t, f = [0, 0.5, 1], [-1, -0.75, 0.6, 1]
    u, g = [0, 0.2, 0.6, 1], [-1, 0.3, 1]
    rate = np.array([[0.0, 3.0], [-4.0, 1e-19]])

    def integrated(times, faces):
        return np.outer(np.diff(times), np.diff(faces))[..., None, None] * rate

    result = conservative_face_regrid(t, f, integrated(t, f), u, g)
    np.testing.assert_allclose(result, integrated(u, g), rtol=1e-14, atol=0.0)


def test_reduces_to_existing_donor_for_one_face_and_roundoff_clock_mismatch():
    src = SolverClock("source", 0.1).edges(0, 0.3)
    dst = SolverClock("partner", 0.15).edges(0, 0.3)
    q = np.array([3.0, -2.0, 1.0])
    result = conservative_face_regrid(src, [0, 1], q[:, None], dst, [0, 1])
    reference = conservative_regrid(src, q, dst, scheme="donor")
    np.testing.assert_allclose(result[:, 0], reference.dst_totals, rtol=1e-14, atol=2e-15)


def test_signed_cancellation_and_nested_mesh_round_trip():
    t, f = [0, 1, 2], [0, 2, 3]
    u, g = [0, 0.3, 1, 2], [0, 0.1, 2, 2.7, 3]
    q = np.array([[1.0, -3.0], [3.0, -1.0]])
    fine = conservative_face_regrid(t, f, q, u, g)
    assert abs(fine.sum()) < 1e-14
    np.testing.assert_allclose(conservative_face_regrid(u, g, fine, t, f), q)


@pytest.mark.parametrize("bad", [[0], [0, 0, 1], [1, 0], [0, np.nan], [0, np.inf],
                                 [[0, 1]], [0, 1j], [0, 2], [0.25, 1]])
def test_rejects_invalid_or_partial_partitions(bad):
    for axis in (0, 1, 3, 4):
        args = [[0, 1], [0, 1], np.ones((1, 1)), [0, 1], [0, 1]]
        args[axis] = bad
        with pytest.raises(ContractError):
            conservative_face_regrid(*args)


def test_large_clock_origin_cannot_mask_partial_coverage():
    origin = 1e12
    with pytest.raises(ContractError, match="same extent"):
        conservative_face_regrid(
            [origin, origin + 1], [0, 1], np.zeros((1, 1)), [origin, origin + 0.75], [0, 1]
        )


@pytest.mark.parametrize("bad", [np.ones(1), np.ones((2, 1)), np.ones((1, 1, 0)),
                                 [[np.inf]], [[np.nan]], [[2j]], [["1"]]])
def test_rejects_malformed_or_nonfinite_integrals(bad):
    with pytest.raises(ContractError):
        conservative_face_regrid([0, 1], [0, 1], bad, [0, 1], [0, 1])


def test_lbm_mass_reaches_staggered_fvm_west_faces_on_another_clock():
    # Measure a one-way boundary exchange, without evolving a coupled solution.
    lbm, fvm = D2Q9(8, 8), StaggeredFVM(5, 5)
    u_lat, dx = 0.04, 1 / lbm.ny
    velocity_scale, _ = lattice_scales(u_lat, dx)
    window = 3 * dx * u_lat
    t = SolverClock("lbm", dx * u_lat).edges(0, window)
    u = SolverClock("fvm", window / 4).edges(0, window)
    f, g = np.linspace(0, 1, lbm.ny + 1), np.linspace(0, 1, fvm.ny + 1)
    lbm.set_equilibrium((u_lat, 0.0))
    sent = []
    for step, dt in enumerate(np.diff(t)):
        profile = u_lat * (1 + 0.1 * step) * np.linspace(0.5, 1, lbm.ny)
        lbm.step({"east": ("velocity", profile, 0.0)})
        sent.append(lbm.interface_flux("east")["mass"] * velocity_scale * dx * dt)
    sent = np.asarray(sent)
    mapped = conservative_face_regrid(t, f, sent, u, g)
    received = []
    for totals, dt in zip(mapped, np.diff(u)):
        fvm.bc_u_west[:] = totals / (dt * fvm.h)
        fvm.apply_bcs()
        received.append(fvm.face_flux("west")["mass"] * fvm.h * dt)
    # The two outward normals are opposite. Check every face before summing.
    assert np.all(sent > 0) and np.ptp(sent) > 0
    np.testing.assert_allclose(received, -mapped, rtol=1e-13)
    np.testing.assert_allclose(np.sum(received), -sent.sum(), rtol=1e-13)
