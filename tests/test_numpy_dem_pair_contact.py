"""Independent pair-force and collision witnesses for the NumPy coupling harness."""
import numpy as np
import pytest

from tensorphysics.coupling_energy.solvers import NumpyDEM2D


@pytest.mark.parametrize("angle", [0.0, 0.7, 2.2])
@pytest.mark.parametrize("speed", [-0.2, 0.0, 0.2])
def test_contact_force_is_negative_potential_gradient_with_compression_damping(angle, speed):
    dem = NumpyDEM2D(n_particles=2, damping=100.0, gravity=0.0)
    n = np.array([np.cos(angle), np.sin(angle)])
    dem.pos = np.array([[0.4, 0.4], [0.4, 0.4] + 0.039 * n])
    dem.vel = np.array([-speed * n / 2, speed * n / 2])
    forces = dem._compute_forces()
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)

    def potential(pos):
        overlap = max(2 * dem.radius - np.linalg.norm(pos[1] - pos[0]), 0.0)
        return 0.5 * dem.stiffness * overlap**2

    eps = 1e-7
    gradient = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            delta = np.zeros((2, 2))
            delta[i, j] = eps
            gradient[i, j] = (potential(dem.pos + delta) - potential(dem.pos - delta)) / (2 * eps)
    np.testing.assert_allclose(
        forces[0], -gradient[0] - dem.damping * max(-speed, 0) * n,
        rtol=1e-7, atol=1e-5,
    )
    assert np.sum((forces + gradient) * dem.vel) <= 1e-6


@pytest.mark.parametrize("dt", [1e-5, 5e-6])
def test_undamped_equal_mass_collision_exchanges_velocities(dt):
    dem = NumpyDEM2D(n_particles=2, damping=0.0, gravity=0.0)
    dem.pos = np.array([[0.48, 0.5], [0.52, 0.5]])
    dem.vel = np.array([[0.1, 0.0], [-0.1, 0.0]])
    e0 = dem.total_energy
    peak_error = 0.0
    for _ in range(round(0.002 / dt)):
        dem.step(dt)
        peak_error = max(peak_error, abs(dem.total_energy / e0 - 1))
    np.testing.assert_allclose(dem.vel[:, 0], [-0.1, 0.1], rtol=0.002)
    np.testing.assert_allclose(dem.momentum(), 0.0, atol=1e-12)
    assert np.linalg.norm(dem.pos[1] - dem.pos[0]) > 2 * dem.radius
    assert peak_error < 0.002
