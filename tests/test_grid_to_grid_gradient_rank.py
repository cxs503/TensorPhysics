import numpy as np
import pytest
from tensorphysics.grid_to_grid_remap.overlap import TriMesh
from tensorphysics.grid_to_grid_remap.remap import _compute_cell_gradients


@pytest.mark.parametrize('scale', [1e-4, 1., 1e4])
def test_rank_one_boundary_gradient(scale):
    mesh = TriMesh(scale * np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]),
                   np.array([[0, 1, 2], [0, 2, 3]]))
    centers = mesh.centroids()
    direction = centers[1] - centers[0]
    field = centers @ np.array([2., -4.])
    expected = (field[1] - field[0]) * direction / (direction @ direction)
    got = _compute_cell_gradients(mesh, field)
    np.testing.assert_allclose(got, np.tile(expected, (2, 1)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got @ direction, field[1]-field[0], rtol=1e-12, atol=1e-12)


def test_full_rank_affine_gradient():
    mesh = TriMesh(np.array([[0., 0.], [1., 0.], [0., 1.], [0., -1.], [1., 1.], [-1., 0.]]),
                   np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4], [0, 2, 5]]))
    expected = np.array([2., -4.])
    field = mesh.centroids() @ expected + 3.
    np.testing.assert_allclose(_compute_cell_gradients(mesh, field)[0], expected, rtol=1e-12, atol=1e-12)


def test_constant_field_and_isolated_triangle():
    mesh = TriMesh(np.array([[0., 0.], [1., 0.], [0., 1.]]), np.array([[0, 1, 2]]))
    np.testing.assert_array_equal(_compute_cell_gradients(mesh, np.array([5.])), np.zeros((1, 2)))
